
import numpy as np
import pytest

from faqia.word2vec import BuscadorWord2Vec
from faqia.word2vec_loader import Word2VecEmbeddings


class PreprocessadorSimples:

    def tokens(self, texto):
        return texto.lower().split()


@pytest.fixture
def embeddings():

    vocab = [
        "ciência",
        "pesquisa",
        "saúde",
        "medicina",
        "estudo",
        "oposto",
    ]

    matrix = np.array([
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.9, 0.1],
        [0.8, 0.2, 0.0],
        [-1.0, 0.0, 0.0],
    ], dtype=np.float32)

    return Word2VecEmbeddings(vocab, matrix)


@pytest.fixture
def base():

    textos = [
        "ciência pesquisa",
        "saúde medicina",
        "fapdf",
    ]

    ids = [10, 20, 30]

    return textos, ids


@pytest.mark.parametrize(
    "metodo", ["mean", "weighted"]
)
def test_indexacao(embeddings, base, metodo):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
        metodo,
    )

    buscador.fit(*base)

    assert buscador.n_documentos == 3
    assert buscador.n_documentos_validos == 2
    assert buscador.n_documentos_nulos == 1
    assert buscador.matriz.shape == (2, 3)
    assert buscador.ids == [10, 20]


@pytest.mark.parametrize(
    "metodo", ["mean", "weighted"]
)
def test_recuperacao(embeddings, base, metodo):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
        metodo,
    ).fit(*base)

    ranking = buscador.buscar("ciência", k=2)

    assert ranking[0][0] == 10
    assert len(ranking) == 2


@pytest.mark.parametrize(
    "metodo", ["mean", "weighted"]
)
def test_consulta_oov(embeddings, base, metodo):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
        metodo,
    ).fit(*base)

    assert buscador.buscar("fapdf") == []


def test_consulta_vazia(embeddings, base):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    ).fit(*base)

    assert buscador.buscar("") == []


def test_documento_nulo_excluido(embeddings, base):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    ).fit(*base)

    ranking = buscador.buscar("ciência", k=10)

    ids = [doc_id for doc_id, _ in ranking]

    assert 30 not in ids


def test_similaridade_negativa(embeddings):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    ).fit(
        ["ciência", "oposto", "fapdf"],
        [10, 20, 30],
    )

    ranking = buscador.buscar("ciência", k=3)

    assert len(ranking) == 2
    assert ranking[1][0] == 20
    assert ranking[1][1] < 0


def test_idf_termo_ausente_corpus(embeddings, base):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
        "weighted",
    ).fit(*base)

    assert "estudo" not in buscador.idf_weights

    assert buscador.idf_oov == pytest.approx(
        np.log(4) + 1
    )

    ranking = buscador.buscar("estudo", k=2)

    assert ranking[0][0] == 10


def test_busca_lote(embeddings, base):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    ).fit(*base)

    consultas = ["ciência", "saúde", "fapdf"]

    resultados = buscador.buscar_lote(
        consultas,
        k=1,
    )

    assert resultados[0][0][0] == 10
    assert resultados[1][0][0] == 20
    assert resultados[2] == []


def test_busca_antes_fit(embeddings):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    )

    with pytest.raises(RuntimeError):
        buscador.buscar("ciência")


def test_metodo_invalido(embeddings):

    with pytest.raises(ValueError):

        BuscadorWord2Vec(
            embeddings,
            PreprocessadorSimples(),
            "invalido",
        )


def test_ids_duplicados(embeddings):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    )

    with pytest.raises(ValueError):

        buscador.fit(
            ["ciência", "saúde"],
            [10, 10],
        )


def test_base_vazia(embeddings):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    )

    with pytest.raises(ValueError):
        buscador.fit([], [])


def test_k_invalido(embeddings, base):

    buscador = BuscadorWord2Vec(
        embeddings,
        PreprocessadorSimples(),
    ).fit(*base)

    with pytest.raises(ValueError):
        buscador.buscar("ciência", k=0)
