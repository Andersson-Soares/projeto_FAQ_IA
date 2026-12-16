
from pathlib import Path

from safetensors import safe_open


RAIZ = Path(__file__).resolve().parent
MODEL_DIR = RAIZ / "models" / "word2vec"

embeddings_path = MODEL_DIR / "embeddings.safetensors"
vocab_path = MODEL_DIR / "vocab.txt"

print("=== VERIFICAÇÃO DO WORD2VEC ===")

# 1. Verificar existência dos arquivos
assert embeddings_path.is_file(), "Embeddings não encontrados."
assert vocab_path.is_file(), "Vocabulário não encontrado."

# 2. Carregar vocabulário
with vocab_path.open("r", encoding="utf-8") as arquivo:
    vocab = [linha.rstrip("\r\n") for linha in arquivo]

print(f"\nPalavras no vocabulário: {len(vocab):,}")
print(f"Palavras únicas: {len(set(vocab)):,}")

# 3. Inspecionar a matriz de embeddings
with safe_open(str(embeddings_path), framework="numpy") as f:
    keys = list(f.keys())

    print(f"\nChaves encontradas: {keys}")

    for key in keys:
        tensor = f.get_slice(key)
        shape = tensor.get_shape()

        print(f"\nChave: {key}")
        print(f"Formato: {shape}")
        print(f"Tipo de dado: {tensor.get_dtype()}")

        if len(shape) == 2:
            print(f"Quantidade de vetores: {shape[0]:,}")
            print(f"Dimensionalidade: {shape[1]}")
            print(f"Compatível com vocabulário: {shape[0] == len(vocab)}")
            print(f"Possui 100 dimensões: {shape[1] == 100}")

# 4. Inspecionar exemplos do vocabulário
print("\nPrimeiras 15 entradas:")
print(vocab[:15])

# 5. Verificar palavras em português
vocab_set = set(vocab)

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

print("\n=== VERIFICAÇÃO DE PALAVRAS ===")

for palavra in palavras:
    status = "Encontrada" if palavra in vocab_set else "OOV"
    print(f"{palavra}: {status}")


print("\n=== DIAGNÓSTICO ADICIONAL ===")

print(f"Tamanho do vocabulário: {vocab_path.stat().st_size:,} bytes")
print(f"Tamanho dos embeddings: {embeddings_path.stat().st_size:,} bytes")

print("\nÚltimas 20 entradas do vocabulário:")

for palavra in vocab[-20:]:
    print(repr(palavra))

from collections import Counter

duplicatas = [
    (palavra, quantidade)
    for palavra, quantidade in Counter(vocab).items()
    if quantidade > 1
]

print("\nEntradas duplicadas:")
print(duplicatas)

print("\nEntradas vazias:")
print(sum(not palavra.strip() for palavra in vocab))

with vocab_path.open("rb") as arquivo:
    conteudo = arquivo.read()

print(f"\nQuantidade de caracteres LF: {conteudo.count(bytes([10]))}")
print(f"Quantidade de caracteres CR: {conteudo.count(bytes([13]))}")

print("\nÚltimos 200 bytes do arquivo:")
print(conteudo[-200:])
