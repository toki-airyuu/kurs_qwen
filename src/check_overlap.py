import pandas as pd

dev = pd.read_excel("../data/dev_pool.xlsx")
test = pd.read_excel("../data/test_set_full.xlsx")

overlap = set(dev["incident_text"].str.strip()) & set(test["incident_text"].str.strip())
print("Пересечений:", len(overlap))