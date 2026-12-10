import pandas as pd
import os
from sklearn.metrics import accuracy_score, f1_score

os.makedirs("results", exist_ok=True)

# 1. Загружаем "ключ ответов" (файл с правильными категориями)
test = pd.read_excel("../data/test_set_full.xlsx")

# Приводим названия столбцов в ключе ответов к единому виду
test.columns = test.columns.str.strip()
if "incident_id" in test.columns:
    test = test.rename(columns={"incident_id": "id"})
elif "UDI" in test.columns:
    test = test.rename(columns={"UDI": "id"})

# Список наших методов (пока только бейзлайны)
methods = [
    {"name": "1. Keyword baseline", "file": "../results/baseline_keyword.xlsx"},
    {"name": "2. ML baseline (TF-IDF)", "file": "../results/baseline_ml.xlsx"},
    {"name": "3. Qwen Zero-shot", "file": "../results/qwen_zero_shot_clean.xlsx"},
    {"name": "4. Qwen Few-shot", "file": "../results/qwen_few_shot_clean.xlsx"},
    {"name": "5. Qwen CoT", "file": "../results/qwen_cot_clean.xlsx"},
]

summary = []

for m in methods:
    if os.path.exists(m["file"]):
        # Читаем предсказания (у нас теперь xlsx, поэтому читаем через read_excel)
        pred = pd.read_excel(m["file"])
        pred.columns = pred.columns.str.strip()

        if "incident_id" in pred.columns:
            pred = pred.rename(columns={"incident_id": "id"})

        # Склеиваем правильные ответы и предсказания по id
        merged = test.merge(pred[["id", "category_pred"]], on="id", how="inner")

        # Считаем метрики
        acc = accuracy_score(merged["true_category"], merged["category_pred"])
        f1 = f1_score(merged["true_category"], merged["category_pred"], average="macro")

        summary.append({
            "method": m["name"],
            "accuracy": round(acc, 3),
            "macro_f1": round(f1, 3),
            "n (инцидентов)": len(merged)
        })
    else:
        print(f"Файл {m['file']} не найден!")

# Сохраняем итоговую таблицу
df_summary = pd.DataFrame(summary)
df_summary.to_excel("../results/summary_metrics_02.xlsx", index=False)

print("Таблица метрик сохранена в results/summary_metrics_02.xlsx")
print("\nРезультаты:")
print(df_summary.to_string(index=False))