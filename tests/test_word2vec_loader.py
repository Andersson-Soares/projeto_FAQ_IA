
import numpy as np
import pytest

from safetensors.numpy import save_file

from faqia.word2vec_loader import (
    Word2VecEmbeddings,
    load_word2vec,
)


@pytest.fixture
def modelo():
    vocab = ["ciência", "educação", "pesquisa"]

    matrix = np.array(
        [
            [1.0, 0.0, 0.5],
            [0.0, 1.0, 0.5],
            [0.5, 0.5, 1.0],
        ],
        dtype=np.float32,
    )

    return Word2VecEmbeddings(vocab, matrix)


def test_quantidade_palavras(modelo):
    assert len(modelo) == 3


def test_dimensionalidade(modelo):
    assert modelo.vector_size == 3


def test_recuperacao_embedding(modelo):
    esperado = np.array(
        [1.0, 0.0, 0.5],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(
        modelo["ciência"],
        esperado,
    )


def test_palavra_existente(modelo):
    assert "educação" in modelo


def test_palavra_oov(modelo):
    assert "inexistente" not in modelo


def test_acesso_palavra_oov(modelo):
    with pytest.raises(KeyError):
        modelo["inexistente"]


def test_get_palavra_oov(modelo):
    assert modelo.get("inexistente") is None


def test_iteracao_vocabulario(modelo):
    assert list(modelo) == [
        "ciência",
        "educação",
        "pesquisa",
    ]


def test_vocabulario_incompativel():
    matrix = np.zeros((3, 100), dtype=np.float32)

    with pytest.raises(ValueError):
        Word2VecEmbeddings(["ciência"], matrix)


def test_vocabulario_duplicado():
    matrix = np.zeros((2, 100), dtype=np.float32)

    with pytest.raises(ValueError):
        Word2VecEmbeddings(
            ["ciência", "ciência"],
            matrix,
        )


def test_matriz_invalida():
    matrix = np.zeros(100, dtype=np.float32)

    with pytest.raises(ValueError):
        Word2VecEmbeddings(["ciência"], matrix)


def test_modelo_vazio():
    matrix = np.zeros((0, 100), dtype=np.float32)

    with pytest.raises(ValueError):
        Word2VecEmbeddings([], matrix)


def test_arquivo_ausente(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_word2vec(tmp_path)


def test_carregamento_safetensors(tmp_path):
    vocab = ["ciência", "educação"]

    matrix = np.arange(
        200,
        dtype=np.float32,
    ).reshape(2, 100)

    (tmp_path / "vocab.txt").write_text(
        "\n".join(vocab) + "\n",
        encoding="utf-8",
    )

    save_file(
        {"embeddings": matrix},
        str(tmp_path / "embeddings.safetensors"),
    )

    embeddings = load_word2vec(tmp_path)

    assert len(embeddings) == 2
    assert embeddings.vector_size == 100

    np.testing.assert_array_equal(
        embeddings["educação"],
        matrix[1],
    )


def test_preservacao_indices(tmp_path):
    vocab = ["ciência", "", "educação"]

    matrix = np.arange(
        300,
        dtype=np.float32,
    ).reshape(3, 100)

    (tmp_path / "vocab.txt").write_text(
        "\n".join(vocab) + "\n",
        encoding="utf-8",
    )

    save_file(
        {"embeddings": matrix},
        str(tmp_path / "embeddings.safetensors"),
    )

    embeddings = load_word2vec(tmp_path)

    assert len(embeddings) == 3

    np.testing.assert_array_equal(
        embeddings["educação"],
        matrix[2],
    )
