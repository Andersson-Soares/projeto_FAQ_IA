from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parent
DATA_DIR = RAIZ / "data" / "processed"

faq = pd.read_csv(DATA_DIR / "faq_base.csv")
teste = pd.read_csv(DATA_DIR / "faq_teste.csv")

print("=== PERGUNTAS CANÔNICAS ===")

print(
    faq[faq["id_faq"].isin([622, 874])]
    .to_string(index=False)
)

print("\n=== PERGUNTAS ALTERNATIVAS ===")

print(
    teste[teste["id_faq"].isin([622, 874])]
    .to_string(index=False)
)

print("\n=== CONSULTAS DUPLICADAS ===")

duplicadas = teste[
    teste["pergunta_alternativa"].duplicated(keep=False)
]

print(duplicadas.to_string(index=False))