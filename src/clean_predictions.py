import pandas as pd
import os

os.makedirs("../results", exist_ok=True)

# Словарь для исправления выдуманных категорий
fix_categories = {
    "mechanical_failure": "mechanical_wear",
    "mechanical": "mechanical_wear",
    "mechanical_fault": "mechanical_wear"
}

files_to_clean = [
    ("../results/ollama-qwen3/qwen_zero_shot_ollama.xlsx", "../results/qwen_zero_shot_clean.xlsx"),
    ("../results/ollama-qwen3/qwen_few_shot_ollama.xlsx", "../results/qwen_few_shot_clean.xlsx"),
    ("../results/ollama-qwen3/qwen_cot_ollama.xlsx", "../results/qwen_cot_clean.xlsx")
]

for input_file, output_file in files_to_clean:
    if os.path.exists(input_file):
        df = pd.read_excel(input_file)

        # 1. Исправляем названия категорий
        df["category_pred"] = df["category_pred"].replace(fix_categories)

        # 2. Запоминаем, сколько было ошибок (для отчета)
        initial_len = len(df)
        error_count = df["category_pred"].isna().sum()
        print(f"{os.path.basename(input_file)}: Всего строк {initial_len}, ошибок (пустых) {error_count}")

        # 3. Удаляем строки, где модель не дала ответа (ошибки)
        # Мы не можем оценивать accuracy там, где модель ничего не ответила
        df_clean = df.dropna(subset=["category_pred"]).copy()

        # 4. Сохраняем
        df_clean.to_excel(output_file, index=False)
        print(f"-> Очищено и сохранено: {output_file} (строк: {len(df_clean)})\n")