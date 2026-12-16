
from pathlib import Path

import numpy as np

from faqia.word2vec_loader import load_word2vec


RAIZ = Path(__file__).resolve().parent
MODEL_DIR = RAIZ / "models" / "word2vec"

print("Carregando Word2Vec...")

embeddings = load_word2vec(MODEL_DIR)

print("\n=== MODELO CARREGADO ===")
print(f"Vocabulário: {len(embeddings):,}")
print(f"Dimensionalidade: {embeddings.vector_size}")

palavras = [
    "universidade",
    "educação",
    "ciência",
    "computação",
    "pesquisa",
    "saúde",
    "informação",
    "não",
]

for palavra in palavras:
    vetor = embeddings[palavra]

    print(f"\nPalavra: {palavra}")
    print(f"Formato: {vetor.shape}")
    print(f"Tipo: {vetor.dtype}")
    print(f"Norma L2: {np.linalg.norm(vetor):.6f}")
    print(f"Valores finitos: {np.isfinite(vetor).all()}")
    print(f"Primeiros 5 valores: {vetor[:5]}")
