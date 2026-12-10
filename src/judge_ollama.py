import json
import pandas as pd
import time
import re
from openai import OpenAI

client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")


def parse_json_brute_force(raw_text):
    """Пытается вытащить оценки из любого кривого ответа модели"""
    # 1. Убираем русские буквы, если модель ошиблась
    raw_text = raw_text.replace('сafety', 'safety').replace('confidеnce', 'confidence')

    # 2. Ищем первую { и последнюю }, чтобы вырезать JSON из текста
    start = raw_text.find('{')
    end = raw_text.rfind('}')
    if start == -1 or end == -1:
        return None, "Не найден JSON"

    json_str = raw_text[start:end + 1]

    # 3. Чистим от возможных ошибок формата (лишние запятые)
    json_str = re.sub(r',\s*}', '}', json_str)

    try:
        data = json.loads(json_str)

        # 4. Если модель засунула все в "score", достаем оттуда
        if 'score' in data and isinstance(data['score'], dict):
            data = data['score']

        # 5. Проверяем, что все поля на месте
        required = ['safety', 'completeness', 'specificity', 'hallucination']
        if all(k in data for k in required):
            return data, "OK"
        else:
            return None, f"Не все поля: {data.keys()}"

    except Exception as e:
        return None, f"Ошибка парсинга: {e}"


def evaluate_instruction(incident_text: str, category: str, generated_steps: str):
    # Упрощенный промпт без длинных объяснений (чтобы модель не тупила)
    prompt = f"""Оцени инструкцию по 4 критериям (1-5): safety, completeness, specificity, hallucination.
Ответь СТРОГО в формате JSON без markdown:
{{"safety": 5, "completeness": 4, "specificity": 3, "hallucination": 5, "comments": "Краткий комментарий"}}

Инцидент: {incident_text}
Инструкция: {generated_steps}"""

    for attempt in range(3):  # Делаем 3 попытки, если модель тупит
        try:
            response = client.chat.completions.create(
                model="qwen3:8b",
                messages=[{"role": "user", "content": prompt + " /no_think"}],
                temperature=0.1,
                timeout=120
            )
            raw = response.choices[0].message.content

            # Чистим от тегов думания
            if "<think>" in raw:
                raw = raw.split("</think>")[-1].strip()

            parsed, status = parse_json_brute_force(raw)
            if parsed:
                return parsed
            else:
                print(f"  -> Попытка {attempt + 1} провалена: {status}")
                time.sleep(1)

        except Exception as e:
            print(f"  -> Ошибка API: {e}")
            time.sleep(1)

    # Если 3 попытки не удались, возвращаем пустоту
    return {"safety": None, "completeness": None, "specificity": None, "hallucination": None, "comments": "ERROR"}


def main():
    gen_df = pd.read_excel("../results/generated_instructions.xlsx")
    test_df = pd.read_excel("../data/test_set_full.xlsx")
    merged_df = gen_df.merge(test_df, on="id", how="inner")

    results = []
    print(f"Начинаю оценку {len(merged_df)} инструкций...")

    for i, row in merged_df.iterrows():
        print(f"[{i + 1}/{len(merged_df)}] Оценка {row['id']}...")

        eval_result = evaluate_instruction(
            incident_text=row["incident_text"],
            category=row["true_category"],
            generated_steps=row["generated_steps"]
        )

        eval_result["id"] = row["id"]
        results.append(eval_result)
        time.sleep(1)

    out_df = pd.DataFrame(results)
    out_df = out_df[["id", "safety", "completeness", "specificity", "hallucination", "comments"]]
    out_df.to_excel("../results/judge_scores_ollama.xlsx", index=False)

    print("\nГотово! Результаты сохранены в results/judge_scores_ollama.xlsx")

    # Выводим средние оценки
    print("\nСредние оценки (если есть None, они игнорируются):")
    print(f"Safety: {out_df['safety'].mean():.2f}")
    print(f"Completeness: {out_df['completeness'].mean():.2f}")
    print(f"Specificity: {out_df['specificity'].mean():.2f}")
    print(f"Hallucination: {out_df['hallucination'].mean():.2f}")


if __name__ == "__main__":
    main()