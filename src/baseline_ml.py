import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)

# 1. Загружаем данные
# Обучаемся на пуле примеров (там есть правильные ответы)
train = pd.read_excel("../data/dev_pool.xlsx")
# Тестируем на чистом файле без ответов (чтобы сохранить честность)
test = pd.read_excel("../data/test_set_qwen.xlsx")

# Переименовываем ID, если нужно
if "incident_id" in test.columns:
    test = test.rename(columns={"incident_id": "id"})

# 2. Создаем и обучаем пайплайн (Векторизация текста + Логистическая регрессия)
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), max_features=5000),
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
)

model.fit(train["incident_text"], train["true_category"])

# 3. Предсказываем
test["category_pred"] = model.predict(test["incident_text"])

# 4. Сохраняем предсказания (только id и ответ, как требует наш пайплайн)
test[["id", "category_pred"]].to_csv("../results/baseline_ml.csv", index=False, encoding='utf-8-sig')

print("Классический ML бейзлайн (TF-IDF + LR) обучен и сохранены предсказания в results/baseline_ml.csv")