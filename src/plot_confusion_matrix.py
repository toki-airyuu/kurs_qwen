import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

os.makedirs("../results", exist_ok=True)

# 1. Загружаем правильные ответы и предсказания
test = pd.read_excel("../data/test_set_full.xlsx")
pred = pd.read_excel("../results/qwen_zero_shot_clean.xlsx") # Можно взять любой метод

# Переименовываем ID, если нужно
if "incident_id" in test.columns: test = test.rename(columns={"incident_id": "id"})

# Склеиваем
merged = test.merge(pred, on="id", how="inner")

# 2. Считаем матрицу
labels = sorted(test["true_category"].unique())
cm = confusion_matrix(merged["true_category"], merged["category_pred"], labels=labels)

# 3. Рисуем график
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title('Матрица ошибок (Zero-shot, Qwen 8B)')
plt.ylabel('Правильный класс (True)')
plt.xlabel('Предсказанный класс (Pred)')
plt.xticks(rotation=45)
plt.tight_layout()

# Сохраняем
plt.savefig("../results/confusion_matrix_zero_shot.png", dpi=300)
print("Матрица ошибок сохранена в results/confusion_matrix_zero_shot.png")