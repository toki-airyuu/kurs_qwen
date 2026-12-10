import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

keywords = {
    "mechanical_wear": ["вибрац", "износ", "люфт", "заклиниван", "скол", "разрыв", "биение", "деформ", "наработк"],
    "electrical_fault": ["драйвер", "замыкан", "обрыв", "питани", "напряжени", "перегруз", "мощност", "автомат", "гул"],
    "software_fault": ["завис", "программ", "plc", "кадр", "коррекц", "обновлен", "режим", "перезапуск"],
    "hydraulic_pneumatic": ["давлени", "гидро", "пневмо", "утечк", "зажим", "цилиндр", "свист", "масл"],
    "cooling_lubrication": ["сож", "смазк", "охлажд", "перегрев", "теплов", "жар", "температур"],
    "instrumentation": ["датчик", "сигнал", "энкодер", "измерен", "разрегулиров", "скачк", "табло", "показани"],
    "other": ["посторонн", "блокировк", "двер", "оптик", "вентиляц", "инициализац", "без причин"],
}

def predict(text):
    t = text.lower()
    scores = {cls: sum(1 for kw in kws if kw in t) for cls, kws in keywords.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"

test = pd.read_excel("../data/test_set_full.xlsx")
test["category_pred"] = test["incident_text"].apply(predict)

acc = accuracy_score(test["true_category"], test["category_pred"])
f1 = f1_score(test["true_category"], test["category_pred"], average="macro")
print(f"Keyword baseline — Accuracy: {acc:.3f}, Macro-F1: {f1:.3f}")

test[["id", "category_pred"]].to_csv("results/baseline_keyword.csv", index=False, encoding='utf-8-sig')