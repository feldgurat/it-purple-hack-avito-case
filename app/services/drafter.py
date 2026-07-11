"""
Infrastructure: генерация текстов черновиков.

Заземлённая схема:
1. Из исходного текста извлекаются фрагменты, относящиеся к целевой категории
   (по словарному матчеру), и общие сведения (опыт, гарантии, цены, выезд).
2. LLM пишет черновик ТОЛЬКО на основе этих фрагментов — меньше галлюцинаций.
3. Самопроверка: черновик должен содержать хотя бы одну ключевую фразу целевой
   категории; иначе — повторная попытка, затем rule-based фолбэк.

Черновики генерируются параллельно. Без API-ключа сервис работает полностью
на rule-based сборке из извлечённых фрагментов.
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from core.domain import AdListing, Draft, IDraftGenerator, MicroCategory
from ml.keywords import KeyPhraseMatcher

log = logging.getLogger(__name__)

SENTENCE_RE = re.compile(r"[^.!?\n•;]+[.!?]?")
GENERAL_INFO_RE = re.compile(
    r"опыт|стаж|гарант|качеств|выезд|замер|смет|договор|скидк|цен[аыу]|руб|₽|бесплатн|срок",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = """Ты копирайтер Авито. Напиши текст объявления для указанной услуги.

Правила:
- Пиши ТОЛЬКО на основе переданных фрагментов исходного объявления. \
Не выдумывай цены, контакты, опыт и услуги, которых в фрагментах нет.
- 2–5 предложений, деловой дружелюбный тон, без хэштегов и КАПСА.
- Объявление должно быть про одну услугу — целевую категорию.

Верни JSON: {"text": "..."}
Только JSON, без пояснений. /no_think"""


class GroundedDraftGenerator(IDraftGenerator):
    def __init__(
        self,
        categories: dict[int, MicroCategory],
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        timeout: float = 60.0,
        max_workers: int = 4,
    ):
        self._categories = categories
        self._matcher = KeyPhraseMatcher(
            {mc.mc_id: mc.key_phrases for mc in categories.values()},
            sorted(categories.keys()),
        )
        self._mc_index = {mc_id: i for i, mc_id in enumerate(sorted(categories.keys()))}
        self._model = model
        self._timeout = timeout
        self._max_workers = max_workers
        self._client = None
        if api_key:
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            log.warning("LLM API key не задан — черновики собираются rule-based")

    # ── Извлечение фрагментов ──────────────────────────────────────────────────

    def _extract(self, ad: AdListing, mc_id: int) -> tuple[list[str], list[str]]:
        """Возвращает (фрагменты про целевую категорию, общие сведения)."""
        sentences = [s.strip(" -–—•*") for s in SENTENCE_RE.findall(ad.full_text)]
        sentences = [s for s in sentences if len(s) > 3]
        idx = self._mc_index[mc_id]
        relevant, general = [], []
        for sent in sentences:
            hits, _ = self._matcher.category_hits(sent)
            if hits[idx] > 0:
                relevant.append(sent)
            elif GENERAL_INFO_RE.search(sent) and not hits.any():
                general.append(sent)
        return relevant[:8], general[:4]

    def _mentions_category(self, text: str, mc_id: int) -> bool:
        hits, _ = self._matcher.category_hits(text)
        return bool(hits[self._mc_index[mc_id]] > 0)

    # ── Генерация ──────────────────────────────────────────────────────────────

    def _fallback_draft(self, mc: MicroCategory, relevant: list[str], general: list[str]) -> str:
        def join(fragments: list[str]) -> str:
            return ". ".join(f.rstrip(".!?").strip() for f in fragments) + "."

        parts = [f"{mc.title} — выполняю следующие работы."]
        if relevant:
            parts.append(join(relevant[:4]))
        if general:
            parts.append(join(general[:2]))
        return " ".join(parts)

    def _llm_draft(self, ad: AdListing, mc: MicroCategory, relevant: list[str], general: list[str], temperature: float) -> str | None:
        fragments = "\n".join(f"- {s}" for s in relevant + general)
        user = (
            f"Целевая категория: {mc.title}\n"
            f"Примеры услуг категории: {'; '.join(mc.key_phrases[:8])}\n\n"
            f"Фрагменты исходного объявления:\n{fragments}"
        )
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            timeout=self._timeout,
        )
        raw = (response.choices[0].message.content or "").strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        text = json.loads(raw).get("text", "").strip()
        return text or None

    def _generate_one(self, ad: AdListing, mc_id: int) -> Draft:
        mc = self._categories[mc_id]
        relevant, general = self._extract(ad, mc_id)

        if self._client is not None:
            for temperature in (0.3, 0.7):  # вторая попытка, если самопроверка не прошла
                try:
                    text = self._llm_draft(ad, mc, relevant, general, temperature)
                except Exception as e:
                    log.warning(f"LLM draft mc_id={mc_id} failed: {e}")
                    break
                if text and self._mentions_category(text, mc_id):
                    return Draft(mc_id=mc_id, mc_title=mc.title, text=text)

        return Draft(mc_id=mc_id, mc_title=mc.title, text=self._fallback_draft(mc, relevant, general))

    def generate(self, ad: AdListing, mc_ids: list[int]) -> list[Draft]:
        mc_ids = [m for m in mc_ids if m in self._categories]
        if not mc_ids:
            return []
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            return list(pool.map(lambda m: self._generate_one(ad, m), mc_ids))
