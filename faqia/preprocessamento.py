"""Etapa 2 - Pipeline de pré-processamento textual para português.

Passos: normalização (NFKC, minúsculas, remoção de URLs) -> remoção de pontuação ->
tokenização -> (lematização opcional, só spaCy com modelo) -> remoção de stopwords ->
remoção de acentos (opcional).

Backends de stopwords/tokenização:
  * "spacy"   : spacy.lang.pt.STOP_WORDS + tokenizador spacy.blank("pt")
                (lematização opcional exige o modelo `pt_core_news_sm`)
  * "nltk"    : nltk.corpus.stopwords("portuguese") (exige o corpus `stopwords` baixado)
  * "builtin" : lista embutida (equivalente à do NLTK), sem dependências externas
  * "auto"    : spacy > nltk > builtin, conforme o que estiver instalado
"""
from __future__ import annotations

import re
import unicodedata
import warnings

_STOPWORDS_BUILTIN = """
a ao aos aquela aquelas aquele aqueles aquilo as até com como da das de dela delas dele deles
depois do dos e ela elas ele eles em entre era eram éramos essa essas esse esses esta está
estamos estão estar estas estava estavam estávamos este esteja estejam estejamos estes esteve
estive estivemos estiver estivera estiveram estivéramos estiverem estivermos estivesse
estivessem estivéssemos estou eu foi fomos for fora foram fôramos forem formos fosse fossem
fôssemos fui há haja hajam hajamos hão havemos haver hei houve houvemos houver houvera houverá
houveram houvéramos houverão houverei houverem houveremos houveria houveriam houveríamos
houvermos houvesse houvessem houvéssemos isso isto já lhe lhes mais mas me mesmo meu meus minha
minhas muito na não nas nem no nos nós nossa nossas nosso nossos num numa o os ou para pela
pelas pelo pelos por qual quando que quem são se seja sejam sejamos sem ser será serão serei
seremos seria seriam seríamos seu seus só somos sou sua suas também te tem têm temos tenha
tenham tenhamos tenho terá terão terei teremos teria teriam teríamos teu teus teve tinha
tinham tínhamos tive tivemos tiver tivera tiveram tivéramos tiverem tivermos tivesse tivessem
tivéssemos tu tua tuas um uma você vocês vos
""".split()

_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_RE_PONTUACAO = re.compile(r"[^\w\s]|_", re.U)
_RE_ESPACOS = re.compile(r"\s+")


def sem_acentos(texto: str) -> str:
    decomposto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in decomposto if unicodedata.category(c) != "Mn")


def normalizar(texto: str) -> str:
    """NFKC + minúsculas + remoção de URLs + espaços colapsados (mantém acentos e pontuação)."""
    t = unicodedata.normalize("NFKC", str(texto)).lower()
    t = _RE_URL.sub(" ", t)
    return _RE_ESPACOS.sub(" ", t).strip()


def remover_pontuacao(texto: str) -> str:
    return _RE_ESPACOS.sub(" ", _RE_PONTUACAO.sub(" ", texto)).strip()


def backends_disponiveis() -> list[str]:
    disp = ["builtin"]
    try:
        from nltk.corpus import stopwords

        stopwords.words("portuguese")
        disp.append("nltk")
    except Exception:
        pass
    try:
        import spacy.lang.pt  # noqa: F401

        disp.append("spacy")
    except Exception:
        pass
    return disp


def _carregar_stopwords(backend: str) -> set[str]:
    if backend == "spacy":
        from spacy.lang.pt.stop_words import STOP_WORDS

        return set(STOP_WORDS)
    if backend == "nltk":
        from nltk.corpus import stopwords

        return set(stopwords.words("portuguese"))
    return set(_STOPWORDS_BUILTIN)


class PreprocessadorTexto:
    """Pré-processador configurável. Use `pp(texto)` -> string com tokens separados por espaço."""

    def __init__(
        self,
        backend: str = "auto",
        remover_acentos: bool = True,
        lematizar: bool = False,
        stopwords_extra=(),
        manter_stopwords=(),
    ):
        disponiveis = backends_disponiveis()
        if backend == "auto":
            backend = "spacy" if "spacy" in disponiveis else "nltk" if "nltk" in disponiveis else "builtin"
        if backend not in disponiveis:
            raise RuntimeError(f"backend '{backend}' indisponível (disponíveis: {disponiveis})")
        self.backend = backend
        self.remover_acentos = remover_acentos

        stops = _carregar_stopwords(backend) | set(stopwords_extra)
        stops -= set(manter_stopwords)
        # compara sem acento para que "não"/"nao" e "você"/"voce" sejam tratados igual
        self._stop_keys = {sem_acentos(normalizar(w)) for w in stops}

        self._nlp = None
        self._lematizar = False
        if backend == "spacy":
            import spacy

            if lematizar:
                try:
                    self._nlp = spacy.load("pt_core_news_sm", disable=["parser", "ner"])
                    self._lematizar = True
                except OSError:
                    warnings.warn("modelo pt_core_news_sm não instalado; seguindo sem lematização")
            if self._nlp is None:
                self._nlp = spacy.blank("pt")
        elif lematizar:
            warnings.warn("lematização só está disponível no backend 'spacy'; ignorando")

    # ------------------------------------------------------------------ núcleo
    def tokens(self, texto: str) -> list[str]:
        t = remover_pontuacao(normalizar(texto))
        if self._nlp is not None:
            if self._lematizar:
                brutos = [tok.lemma_.lower() for tok in self._nlp(t) if not tok.is_space]
            else:
                brutos = [tok.text for tok in self._nlp.make_doc(t) if not tok.is_space]
        else:
            brutos = t.split()
        saida = []
        for tok in brutos:
            chave = sem_acentos(tok)
            if not chave or chave in self._stop_keys:
                continue
            saida.append(chave if self.remover_acentos else tok)
        return saida

    def __call__(self, texto: str) -> str:
        return " ".join(self.tokens(texto))

    def transformar_lote(self, textos) -> list[str]:
        return [self(t) for t in textos]

    def __repr__(self):
        return f"PreprocessadorTexto(backend={self.backend!r}, remover_acentos={self.remover_acentos})"
