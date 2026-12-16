
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from faqia.word2vec_loader import Word2VecEmbeddings

EmbeddingTable = Mapping[str, NDArray[np.float64]]


def _get_embedding_dimension(embeddings: EmbeddingTable) -> int:
    """
    Obtém e valida a dimensão dos vetores da tabela de embeddings.
    """
    if isinstance(embeddings, Word2VecEmbeddings):
        return embeddings.vector_size
    if not embeddings:
        raise ValueError("A tabela de embeddings está vazia.")

    first_vector = np.asarray(next(iter(embeddings.values())), dtype=float)

    if first_vector.ndim != 1 or first_vector.size == 0:
        raise ValueError("Os embeddings devem ser vetores 1D não vazios.")

    dimension = first_vector.size

    for word, vector in embeddings.items():
        vector = np.asarray(vector, dtype=float)

        if vector.ndim != 1 or vector.size != dimension:
            raise ValueError(
                f"Embedding inválido para a palavra '{word}'. "
                f"Esperada dimensão {dimension}."
            )

        if not np.all(np.isfinite(vector)):
            raise ValueError(
                f"Embedding contém valores não finitos: '{word}'."
            )

    return dimension


def mean_embedding(
    tokens: Sequence[str],
    embeddings: EmbeddingTable
) -> NDArray[np.float64]:
    """
    Calcula a média aritmética dos embeddings das palavras conhecidas.

    Palavras fora do vocabulário são ignoradas.

    Se nenhuma palavra for encontrada, retorna um vetor zero.
    """
    dimension = _get_embedding_dimension(embeddings)

    vectors = [
        np.asarray(embeddings[token], dtype=float)
        for token in tokens
        if token in embeddings
    ]

    if not vectors:
        return np.zeros(dimension, dtype=float)

    return np.mean(vectors, axis=0)


def weighted_embedding(
    tokens: Sequence[str],
    embeddings: EmbeddingTable,
    idf_weights: Mapping[str, float]
) -> NDArray[np.float64]:
    """
    Calcula a média ponderada dos embeddings utilizando pesos IDF.

    Palavras fora do vocabulário são ignoradas.

    Para cada palavra conhecida, exige um peso IDF não negativo
    e finito.

    Se nenhuma palavra for encontrada ou a soma dos pesos for zero,
    retorna um vetor zero.
    """
    dimension = _get_embedding_dimension(embeddings)

    weighted_sum = np.zeros(dimension, dtype=float)
    total_weight = 0.0

    for token in tokens:

        if token not in embeddings:
            continue

        if token not in idf_weights:
            raise KeyError(
                f"Peso IDF não encontrado para a palavra '{token}'."
            )

        weight = float(idf_weights[token])

        if not np.isfinite(weight) or weight < 0:
            raise ValueError(
                f"Peso IDF inválido para a palavra '{token}'."
            )

        vector = np.asarray(embeddings[token], dtype=float)

        weighted_sum += weight * vector
        total_weight += weight

    if total_weight == 0:
        return np.zeros(dimension, dtype=float)

    return weighted_sum / total_weight
