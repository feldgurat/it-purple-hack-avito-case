"""
Infrastructure: LLM-based shouldSplit classifier.
"""

from openai import OpenAI

from core.domain import ISplitDecider, AdListing, MicroCategory


class LlmSplitDecider(ISplitDecider):
    """Решает shouldSplit через LLM с few-shot промптом."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        categories: dict[int, MicroCategory],
    ):
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._system_prompt = self._build_prompt(categories)

    def should_split(self, ad: AdListing, detected_mc_ids: list[int]) -> tuple[bool, float | None]:
        # Быстрый путь: если не найдены другие категории — не делим
        other_ids = [mid for mid in detected_mc_ids if mid != ad.source_mc_id]
        if not other_ids:
            return False, 1.0

        user_msg = f'Объявление (категория: {ad.source_mc_title}):\n"{ad.description}"'

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                timeout=60,
            )

            raw = response.choices[0].message.content
            if raw is None:
                reasoning = getattr(response.choices[0].message, "reasoning", None)
                if reasoning:
                    raw = reasoning.strip().split("\n")[-1]

            result = self._parse_bool(raw)
            if result is not None:
                return result, None

        except Exception:
            pass

        # Fallback: не делим
        return False, 0.0

    @staticmethod
    def _parse_bool(raw: str | None) -> bool | None:
        if raw is None:
            return None
        raw = raw.strip().lower().strip(".,;:!\"'`")
        if "true" in raw:
            return True
        if "false" in raw:
            return False
        return None

    @staticmethod
    def _build_prompt(categories: dict[int, MicroCategory]) -> str:
        cat_lines = [f"{mc.mc_id}: {mc.title}" for mc in categories.values()]

        return f"""Ты эксперт по объявлениям услуг ремонта на Авито. Объявление опубликовано в одной микрокатегории. Определи: предлагает ли исполнитель услуги из ДРУГИХ микрокатегорий КАК САМОСТОЯТЕЛЬНЫЕ (не как часть комплекса)?

Микрокатегории:
{chr(10).join(cat_lines)}

ВАЖНО: ~80% объявлений НЕ нужно делить. Простое перечисление услуг — это НЕ повод для сплита.

shouldSplit = true ТОЛЬКО если выполняются ОБА условия:
1. В тексте упомянуты услуги из других микрокатегорий
2. И есть ЯВНЫЕ признаки, что эти услуги предлагаются КАК ОТДЕЛЬНЫЕ:
   - слова "частично", "отдельно", "по отдельным видам работ"
   - каждая услуга описана отдельным блоком с деталями
   - структура "-электрик: [детали]. -сантехник: [детали]."
   - объявление в категории "ремонт под ключ", но описывает ТОЛЬКО одну узкую услугу

shouldSplit = false если:
- услуги просто перечислены через запятую
- перечислены как состав ремонта: "все виды отделочных работ", "ремонт под ключ"
- написано "и многое другое", "и т.д."
- нет конкретных услуг из других микрокатегорий

Пример 1 → true
Категория: Ремонт квартир и домов под ключ
"Все работы на высшем уровне. электрик. Замена розеток, выключателей, новая проводка. -сантехник. установка унитаза. Замена смесителя. -укладка керамической плитки и керамогранита. -Настил, устройство новых полов. Укладка Ламината. -Работа с гипсокартоном."
Почему: каждая услуга — отдельный блок с деталями.

Пример 2 → true
Категория: Ремонт квартир и домов под ключ
"-Ремонт, отделка квартир, домов, офисов. Электрика. Сантехника. Частично и под ключ."
Почему: "частично" — явный маркер отдельных услуг.

Пример 3 → true
Категория: Ремонт квартир и домов под ключ
"Реставрация паркета и деревянных полов, и настила ламината"
Почему: описывает ТОЛЬКО одну узкую услугу из другой микрокатегории.

Пример 4 → false
Категория: Ремонт квартир и домов под ключ
"Ремонт отделка квартир. Все виды отделочных работ. Декоративный камень, мозаика кафель. Шпаклёвка, штукатурка обои. Ламинат, линолеум. Электрика сантехника."
Почему: перечисление через запятую — состав ремонта, не отдельные направления.

Пример 5 → false
Категория: Ремонт квартир и домов под ключ
"Ремонт квартир, домов, офисов под ключ. Все виды работ. ШТУКАТУРКА ПЛИТКА ЭЛЕКТРИКА И тд."
Почему: "все виды работ" + перечисление + "и тд" = описание комплекса.

Пример 6 → false
Категория: Ремонт квартир и домов под ключ
"Предлагаю услуги укладки ламината, укладки плитки, шпаклёвка стен, установка розеток и многое другое."
Почему: перечисление через запятую + "и многое другое".

Пример 7 → false
Категория: Ремонт квартир и домов под ключ
"Всё виды строительных работ. Качественно, в срок и по разумным ценам."
Почему: нет конкретных услуг из других микрокатегорий.

Верни ТОЛЬКО true или false. /no_think"""
