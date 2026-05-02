"""
    python test.py --url http://localhost:8000 --input rnc_test.csv --output rnc_test_result.csv
"""

import argparse
import csv
import json
import time
import sys

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000", help="Базовый URL FastAPI")
    parser.add_argument("--input", default="rnc_test.csv", help="Входной CSV")
    parser.add_argument("--output", default="rnc_test_result.csv", help="Выходной CSV")
    args = parser.parse_args()

    endpoint = f"{args.url}/api/v1/analyze"

    # Читаем все строки
    rows = []
    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Всего запросов: {len(rows)}")
    print(f"Endpoint: {endpoint}")
    print()

    total_time = 0
    errors = 0

    for i, row in enumerate(rows):
        req_data = json.loads(row["request"])

        payload = {
            "source_mc_id": req_data["mcId"],
            "source_mc_title": req_data["mcTitle"],
            "title": "",
            "description": req_data["description"],
        }

        try:
            start = time.perf_counter()
            resp = requests.post(endpoint, json=payload, timeout=120)
            elapsed = time.perf_counter() - start
            total_time += elapsed

            if resp.status_code == 200:
                response_data = resp.json()

                # Формируем ответ в формате задания
                result = {
                    "detectedMcIds": response_data["detected_mc_ids"],
                    "shouldSplit": response_data["should_split"],
                    "drafts": [
                        {
                            "mcId": d["mc_id"],
                            "mcTitle": d["mc_title"],
                            "text": d["text"],
                        }
                        for d in response_data.get("drafts", [])
                    ],
                }

                row["response"] = json.dumps(result, ensure_ascii=False)

                split_str = "SPLIT" if result["shouldSplit"] else "no"
                mc_str = str(result["detectedMcIds"])
                drafts_count = len(result["drafts"])

                print(
                    f"{i+1:>4}/{len(rows)} "
                    f"item={req_data['itemId']:<6} "
                    f"{split_str:<6} "
                    f"mc={mc_str:<30} "
                    f"drafts={drafts_count} "
                    f"[{elapsed:.1f}s]"
                )
            else:
                errors += 1
                row["response"] = ""
                print(f"{i+1:>4}/{len(rows)} item={req_data['itemId']:<6} ERROR {resp.status_code}: {resp.text[:100]}")

        except Exception as e:
            errors += 1
            row["response"] = ""
            print(f"{i+1:>4}/{len(rows)} item={req_data['itemId']:<6} EXCEPTION: {e}")

    # Записываем результат
    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["request", "response"])
        writer.writeheader()
        writer.writerows(rows)

    avg = total_time / len(rows) if rows else 0
    print(f"\n{'='*60}")
    print(f"Готово: {len(rows) - errors}/{len(rows)} успешных")
    print(f"Ошибок: {errors}")
    print(f"Общее время: {total_time:.1f}s")
    print(f"Среднее время: {avg:.1f}s")
    print(f"Результат: {args.output}")


if __name__ == "__main__":
    main()