import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
import re

client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")

# 1. Загружаем базу знаний
with open("../data/manual.txt", "r", encoding="utf-8") as f:
    manual_text = f.read()

# Разбиваем по тегам
sections = re.split(r'\[TAG: (.*?)\]', manual_text)
# Получаем словарь: {'electrical_fault': 'текст...', 'hydraulic_pneumatic': 'текст...'}
manual_db = {}
for i in range(1, len(sections), 2):
    category = sections[i].strip()
    text = sections[i+1].strip()
    manual_db[category] = text

# 2. Наш инцидент
incident_text = "Падение давления в гидросистеме зажима заготовки, деталь не фиксируется."
category = "hydraulic_pneumatic"

# 3. ЖЕСТКИЙ ПОИСК: берем контекст только из нужного раздела!
if category in manual_db:
    retrieved_context = manual_db[category]
    print(f"Найден контекст для {category}:\n{retrieved_context}\n")
else:
    retrieved_context = "Документация для данной категории отсутствует."
    print(retrieved_context)

# 4. Генерация
prompt = f"""
Ты — инженер по обслуживанию. Составь пошаговую инструкцию по устранению инцидента, опираясь ИСКЛЮЧИТЕЛЬНО на приведенный ниже фрагмент технической документации. 
Если в документации нет нужной информации, напиши "НЕДОСТАТОЧНО ДАННЫХ".

Фрагмент документации:
{retrieved_context}

Инцидент: {incident_text}
Категория: {category}

Инструкция (нумерованный список):
"""

response = client.chat.completions.create(
    model="qwen3:8b",
    messages=[{"role": "user", "content": prompt + " /no_think"}],
    temperature=0.1
)

print("Сгенерированная RAG-инструкция:")
print(response.choices[0].message.content)