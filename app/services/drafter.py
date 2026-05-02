"""
Infrastructure: генерация текстов черновиков через LLM.
"""

import json
import logging

from openai import OpenAI

from core.domain import IDraftGenerator, AdListing, Draft, MicroCategory

log = logging.getLogger(__name__)


class LlmDraftGenerator(IDraftGenerator):
    """Генерирует черновики объявлений через LLM."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        categories: dict[int, MicroCategory],
    ):
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._categories = categories

    def generate(self, ad: AdListing, mc_ids: list[int]) -> list[Draft]:
        targets = []
        for mc_id in mc_ids:
            if mc_id in self._categories:
                mc = self._categories[mc_id]
                targets.append({"mcId": mc.mc_id, "mcTitle": mc.title})

        if not targets:
            return []

        system = """Ты копирайтер для Авито. Напиши тексты объявлений для указанных микрокатегорий на основе исходного объявления.

Правила:
- Каждый черновик должен быть самостоятельным объявлением для конкретной услуги
- Используй информацию из исходного текста (опыт, цены, контакты)
- Черновик должен быть 2-5 предложений
- Не копируй исходный текст целиком, выдели только релевантное

Верни JSON-массив:
[{"mcId": 102, "mcTitle": "Сантехника", "text": "..."}]

Только JSON, без пояснений. /no_think"""

        user = f"""Исходное объявление (категория: {ad.source_mc_title}):
"{ad.description}"

Создай черновики для: {json.dumps(targets, ensure_ascii=False)}"""

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.3,
                timeout=90,
            )

            raw = response.choices[0].message.content or ""
            raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

            drafts_data = json.loads(raw)
            return [
                Draft(
                    mc_id=d["mcId"],
                    mc_title=d["mcTitle"],
                    text=d["text"],
                )
                for d in drafts_data
                if "mcId" in d and "text" in d
            ]

        except Exception as e:
            log.warning(f"Draft generation failed: {e}")
            # Fallback: пустые черновики с заглушками
            return [
                Draft(
                    mc_id=mc_id,
                    mc_title=self._categories[mc_id].title,
                    text="",
                )
                for mc_id in mc_ids
                if mc_id in self._categories
            ]


class StubDraftGenerator(IDraftGenerator):
    """Заглушка — возвращает пустые черновики. Для тестов без LLM."""

    def __init__(self, categories: dict[int, MicroCategory]):
        self._categories = categories

    def generate(self, ad: AdListing, mc_ids: list[int]) -> list[Draft]:
        return [
            Draft(
                mc_id=mc_id,
                mc_title=self._categories[mc_id].title,
                text="",
            )
            for mc_id in mc_ids
            if mc_id in self._categories
        ]
