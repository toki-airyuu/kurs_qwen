import os
import json
import time
import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, ValidationError

# 1. Подключение к локальному Ollama (ключ-заглушка, Ollama его игнорирует)
client = OpenAI(
    api_key="ollama",  # обязательно, но игнорируется
    base_url="http://localhost:11434/v1",
)

# 2. Строгая схема ответа (валидация)
class QwenResponse(BaseModel):
    category: str
    confidence: float


def classify_incident(text: str, prompt_path: str, incident_id: str) -> dict:
    with open(prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    try:
        # 1. Включаем потоковый режим (stream=True)
        stream = client.chat.completions.create(
            model="qwen3:8b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Описание: «{text}» /no_think"},
            ],
            temperature=0.2,
            top_p=0.9,
            timeout=200,
            stream=True,
            extra_body={"think": False},
            response_format={
                "type": "json_object",
                "schema": QwenResponse.model_json_schema()
            }
        )

        # 2. Выводим в консоль ID инцидента, чтобы понимать, где мы находимся
        print(f"\n--- [{incident_id}] Начало генерации ---")
        print("Модель отвечает: ", end="", flush=True)

        full_content = ""
        # 3. Читаем поток по кусочкам (чанкам) и сразу печатаем
        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                delta = chunk.choices[0].delta.content
                full_content += delta
                # end="" и flush=True заставляют PyCharm печатать символы сразу
                print(delta, end="", flush=True)

        print("\n--- Конец генерации ---")

        # 4. Дальше обрабатываем полный полученный текст как обычно
        raw_content = full_content
        if "<think>" in raw_content:
            raw_content = raw_content.split("</think>")[-1].strip()
        if raw_content.startswith("```json"):
            raw_content = raw_content[7:]
        if raw_content.endswith("```"):
            raw_content = raw_content[:-3]
        raw_content = raw_content.strip()

        parsed = json.loads(raw_content)
        validated = QwenResponse(**parsed)

        return {
            "category_pred": validated.category,
            "confidence": validated.confidence,
            "status": "ok",
        }

    except ValidationError as e:
        return {"category_pred": None, "confidence": None, "status": f"validation_error: {e}"}
    except json.JSONDecodeError as e:
        return {"category_pred": None, "confidence": None, "status": f"json_error: {e}"}
    except Exception as e:
        return {"category_pred": None, "confidence": None, "status": f"api_error: {e}"}

def run_batch(input_file: str, output_file: str, prompt_path: str):
    df = pd.read_excel(input_file)
    results = []

    print(f"Обработка {len(df)} инцидентов через Ollama...")

    for i, row in df.iterrows():
        # Передаем row["id"] в функцию
        res = classify_incident(row["incident_text"], prompt_path, row["id"])
        res["id"] = row["id"]
        results.append(res)

        if (i + 1) % 10 == 0:
            print(f"Готово: {i + 1} из {len(df)}")

    out = pd.DataFrame(results)
    out.to_excel(output_file, index=False)

    errors = out[out["status"] != "ok"]
    print(f"Сохранено в {output_file}. Ошибок: {len(errors)}")

if __name__ == "__main__":
    # Zero-shot
    run_batch("../data/test_set_qwen.xlsx", "../results/qwen_cot_ollama.xlsx", "../prompts/CoT/CoTprompt1.txt")
    """
    run_batch("../data/test_set_qwen.xlsx", "../results/qwen_few_shot_ollama.xlsx", "../prompts/few-shot/FWprompt1.txt")

    run_batch(
        "../data/test_set_qwen.xlsx",
        "../results/qwen_zero_shot_ollama.xlsx",
        "../prompts/zero-shot/ZSprompt1.txt",
    )
    """
    # Для few-shot и CoT: раскомментируйте и замените путь к промпту
    # run_batch("data/test_set_qwen.xlsx", "results/qwen_few_shot_ollama.xlsx", "prompts/FWprompt1.txt")
    #