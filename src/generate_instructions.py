import json
import pandas as pd
from openai import OpenAI

client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")

# Берем 10 инцидентов из теста
test = pd.read_excel("../data/test_set_full.xlsx").head(10)
with open("../prompts/generated_steps/GSprompt1.txt", "r", encoding="utf-8") as f:
    prompt_template = f.read()

results = []
for _, row in test.iterrows():
    # В генерации мы подаем ПРАВИЛЬНУЮ категорию, чтобы не зависеть от ошибок классификатора
    prompt = prompt_template.replace("{category}", row["true_category"]).replace("{incident_text}",
                                                                                 row["incident_text"])

    print(f"Генерация для {row['id']}...")
    try:
        response = client.chat.completions.create(
            model="qwen3:8b",
            messages=[{"role": "user", "content": prompt + " /no_think"}],
            temperature=0.3,
            timeout=120
        )
        text = response.choices[0].message.content
        results.append({"id": row["id"], "generated_steps": text})
    except Exception as e:
        print(f"Ошибка для {row['id']}: {e}")

pd.DataFrame(results).to_excel("../results/generated_instructions.xlsx", index=False)
print("Сохранено в results/generated_instructions.xlsx")