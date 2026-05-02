"""
Presentation layer: Pydantic schemas for API request/response.
"""

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    source_mc_id: int = Field(..., description="ID исходной микрокатегории", examples=[101])
    source_mc_title: str = Field(..., description="Название исходной микрокатегории", examples=["Ремонт квартир и домов под ключ"])
    title: str = Field("", description="Заголовок объявления", examples=["Ремонт квартир"])
    description: str = Field(..., description="Текст объявления", examples=["Выполняем ремонт под ключ. Также отдельно делаем электрику, сантехнику."])

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "source_mc_id": 101,
                    "source_mc_title": "Ремонт квартир и домов под ключ",
                    "title": "Ремонт квартир",
                    "description": "Все работы на высшем уровне. электрик. Замена розеток, выключателей, новая проводка. -сантехник. установка унитаза. Замена смесителя. - укладка керамической плитки и керамогранита.",
                }
            ]
        }
    }


class DraftResponse(BaseModel):
    mc_id: int = Field(..., description="ID микрокатегории черновика")
    mc_title: str = Field(..., description="Название микрокатегории")
    text: str = Field(..., description="Текст черновика")


class AnalyzeResponse(BaseModel):
    detected_mc_ids: list[int] = Field(..., description="Обнаруженные микрокатегории")
    should_split: bool = Field(..., description="Нужно ли создавать дополнительные черновики")
    split_mc_ids: list[int] = Field(..., description="Микрокатегории для черновиков")
    drafts: list[DraftResponse] = Field(default_factory=list, description="Сгенерированные черновики")
    confidence: float | None = Field(None, description="Уверенность shouldSplit решения")
    elapsed_seconds: float = Field(..., description="Время выполнения (сек)")


class CategoryResponse(BaseModel):
    mc_id: int
    title: str
    key_phrases: list[str]


class HealthResponse(BaseModel):
    status: str
    detector_loaded: bool
    llm_available: bool
