"""Testes rápidos. Rode com:  python -m pytest -q   (ou: python tests/test_basico.py)"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from faqia.dados import extrair_resposta, parafrasear_por_regras
from faqia.preprocessamento import PreprocessadorTexto, normalizar, remover_pontuacao
from faqia.tfidf import BuscadorTFIDF, avaliar


def test_extrair_resposta_formatos():
    assert extrair_resposta("{'text': ['abc'], 'answer_start': [0]}") == "abc"
    assert extrair_resposta('{"text": ["xyz"], "answer_start": [3]}') == "xyz"
    assert extrair_resposta({"text": ["dict"]}) == "dict"
    assert extrair_resposta("{'text': array(['com array'], dtype=object), 'answer_start': array([1])}") == "com array"


def test_normalizacao_e_pontuacao():
    assert normalizar("  Olá,   MUNDO!  http://x.com ") == "olá, mundo!"
    assert remover_pontuacao("olá, mundo! (teste)") == "olá mundo teste"


def test_preprocessamento_remove_stopwords_pontuacao_acentos():
    pp = PreprocessadorTexto(backend="builtin")
    assert pp("Como faço a matrícula em disciplinas?") == "faco matricula disciplinas"
    assert pp("Você NÃO sabe?") == "sabe"
    assert PreprocessadorTexto("builtin", remover_acentos=False)("Matrícula já feita") == "matrícula feita"


def test_manter_stopwords():
    pp = PreprocessadorTexto("builtin", manter_stopwords=["quando"])
    assert "quando" in pp("Quando é a prova?").split()


def test_parafrase_por_regras_difere_e_e_pergunta():
    rng = random.Random(0)
    for q in ["Quando foi fundada a escola?", "Onde fica a reitoria?", "Quantos alunos existem?"]:
        p = parafrasear_por_regras(q, rng)
        assert p != q and p.endswith("?")


def test_busca_tfidf_recupera_item_correto():
    textos = ["como matricular em disciplinas", "onde fica a biblioteca", "quando é a formatura"]
    b = BuscadorTFIDF().fit(textos, [10, 11, 12])
    assert b.buscar("biblioteca fica onde", k=1)[0][0] == 11
    assert b.buscar("zzz qqq", k=3) == []  # sem sobreposição -> sem resultado
    m = avaliar(b, ["matricular disciplinas", "formatura quando"], [10, 12])
    assert m["acc@1"] == 1.0 and m["mrr@10"] == 1.0


if __name__ == "__main__":
    for nome, fn in list(globals().items()):
        if nome.startswith("test_"):
            fn()
            print("ok", nome)
