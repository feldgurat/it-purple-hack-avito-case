"""
Загрузка справочника микрокатегорий.
"""

import csv
from core.domain import MicroCategory


MC_IDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
MC_INDEX = {mc_id: i for i, mc_id in enumerate(MC_IDS)}
NUM_LABELS = len(MC_IDS)


def load_categories(csv_path: str) -> dict[int, MicroCategory]:
    categories = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mc_id = int(row["mcId"])
            phrases = [p.strip() for p in row["keyPhrases"].split(";") if p.strip()]
            categories[mc_id] = MicroCategory(
                mc_id=mc_id,
                title=row["mcTitle"],
                key_phrases=phrases,
            )
    return categories
