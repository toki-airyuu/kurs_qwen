import pandas as pd
from rouge_score import rouge_scorer
from bert_score import score

# Загружаем сгенерированные и эталонные
gen = pd.read_excel("../results/generated_instructions.xlsx")
ref = pd.read_excel("../data/reference_instructions.xlsx")
df = gen.merge(ref, on="id")

# 1. ROUGE-L
scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
rouge_scores = [scorer.score(r, g)['rougeL'].fmeasure for r, g in zip(df['reference_steps'], df['generated_steps'])]
df['ROUGE_L'] = rouge_scores

# 2. BERTScore (используем русскоязычную модель rubert-tiny2)
P, R, F1 = score(df['generated_steps'].tolist(), df['reference_steps'].tolist(),
                 lang="ru", verbose=True)
df['BERTScore_F1'] = F1.tolist()

print(df[['id', 'ROUGE_L', 'BERTScore_F1']])
print(f"Средний ROUGE-L: {df['ROUGE_L'].mean():.3f}")
print(f"Средний BERTScore: {df['BERTScore_F1'].mean():.3f}")

df[['id', 'ROUGE_L', 'BERTScore_F1']].to_excel("../results/gen_metrics.xlsx", index=False)