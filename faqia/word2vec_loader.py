
"""Carregamento dos embeddings Word2Vec pré-treinados do NILC."""

from pathlib import Path
from collections.abc import Mapping

import numpy as np
from safetensors.numpy import load_file


class Word2VecEmbeddings(Mapping):
    """Interface de acesso aos embeddings por palavra."""

    def __init__(self, vocab, matrix):
        if matrix.ndim != 2:
            raise ValueError(
                "A matriz de embeddings deve ser bidimensional."
            )

        if len(vocab) != matrix.shape[0]:
            raise ValueError(
                "O vocabulário e a matriz possuem tamanhos diferentes."
            )

        if not vocab or matrix.shape[1] == 0:
            raise ValueError("O modelo não pode ser vazio.")

        if len(set(vocab)) != len(vocab):
            raise ValueError(
                "O vocabulário possui entradas duplicadas."
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError(
                "A matriz contém valores não finitos."
            )
        self._matrix = matrix
        self._word_to_index = {
            word: index
            for index, word in enumerate(vocab)
        }

    @property
    def vector_size(self):
        """Dimensionalidade dos embeddings."""
        return self._matrix.shape[1]

    def __getitem__(self, word):
        index = self._word_to_index[word]
        return self._matrix[index]

    def __contains__(self, word):
        return word in self._word_to_index

    def __iter__(self):
        return iter(self._word_to_index)

    def __len__(self):
        return len(self._word_to_index)


def load_word2vec(model_dir):
    """Carrega o vocabulário e a matriz Word2Vec do NILC."""

    model_dir = Path(model_dir)

    vocab_path = model_dir / "vocab.txt"
    embeddings_path = model_dir / "embeddings.safetensors"

    if not vocab_path.is_file():
        raise FileNotFoundError(vocab_path)

    if not embeddings_path.is_file():
        raise FileNotFoundError(embeddings_path)

    with vocab_path.open("r", encoding="utf-8") as file:
        vocab = [
            line.rstrip("\r\n")
            for line in file
        ]

    tensors = load_file(str(embeddings_path))

    if "embeddings" not in tensors:
        raise KeyError(
            "Chave 'embeddings' não encontrada."
        )

    matrix = tensors["embeddings"]

    if matrix.dtype != np.float32:
        raise ValueError(
            "Esperava-se uma matriz float32."
        )

    if matrix.ndim != 2 or matrix.shape[1] != 100:
        raise ValueError(
            "Esperava-se uma matriz com 100 dimensões."
        )

    return Word2VecEmbeddings(vocab, matrix)
