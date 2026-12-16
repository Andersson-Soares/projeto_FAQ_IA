"""Etapa 3 - Baseline léxica: recuperação de FAQ com TF-IDF + similaridade de cosseno.

"TF-IDF direto" = `BuscadorTFIDF(preprocessador=None)`: o TfidfVectorizer recebe o texto cru
(apenas o lowercase padrão do scikit-learn). Com `preprocessador`, o texto passa antes pelo
pipeline da Etapa 2.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class BuscadorTFIDF:
    def __init__(self, preprocessador=None, analyzer="word", ngram_range=(1, 1),
                 sublinear_tf=False, min_df=1):
        self.preprocessador = preprocessador
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.min_df = min_df
        self.tempo_prep_indice_s = 0.0
        self.tempo_fit_s = 0.0

    # ------------------------------------------------------------------ internos
    def _prep(self, texto: str) -> str:
        return self.preprocessador(texto) if self.preprocessador is not None else texto

    def _novo_vetorizador(self) -> TfidfVectorizer:
        kw = dict(analyzer=self.analyzer, ngram_range=self.ngram_range,
                  sublinear_tf=self.sublinear_tf, min_df=self.min_df)
        if self.preprocessador is not None:
            kw["lowercase"] = False  # já normalizado
            if self.analyzer == "word":
                kw["tokenizer"] = str.split
                kw["token_pattern"] = None
        return TfidfVectorizer(**kw)

    def _topk(self, scores: np.ndarray, k: int):

        if (
                isinstance(k, bool)
                or not isinstance(k, (int, np.integer))
                or k <= 0
        ):
            raise ValueError(
                "k deve ser um inteiro positivo."
            )

        idx = np.argsort(-scores, kind="stable")

        return [
            (int(self.ids[i]), float(scores[i]))
            for i in idx[:k]
            if scores[i] > 0
        ]

    # ------------------------------------------------------------------ API
    def fit(self, textos, ids):
        self.ids = np.asarray(list(ids))
        t0 = time.perf_counter()
        corpus = [self._prep(t) for t in textos]
        t1 = time.perf_counter()
        self.vec = self._novo_vetorizador()
        self.matriz = self.vec.fit_transform(corpus)  # linhas L2-normalizadas -> produto = cosseno
        t2 = time.perf_counter()
        self.tempo_prep_indice_s = t1 - t0
        self.tempo_fit_s = t2 - t1
        return self

    def buscar(self, consulta: str, k: int = 5):
        q = self.vec.transform([self._prep(consulta)])
        scores = (self.matriz @ q.T).toarray().ravel()
        return self._topk(scores, k)

    def buscar_lote(self, consultas, k: int = 5):
        q = self.vec.transform([self._prep(c) for c in consultas])
        scores = (q @ self.matriz.T).toarray()
        return [self._topk(linha, k) for linha in scores]


def avaliar(buscador: BuscadorTFIDF, consultas, gabarito_ids, ks=(1, 3, 5), k_mrr=10) -> dict:
    """Acurácia@k (o id correto está entre os k primeiros) e MRR@k_mrr."""
    k_max = max(max(ks), k_mrr)
    rankings = buscador.buscar_lote(consultas, k=k_max)
    gabarito_ids = list(gabarito_ids)
    resultado = {}
    for k in ks:
        acertos = sum(g in [i for i, _ in r[:k]] for r, g in zip(rankings, gabarito_ids))
        resultado[f"acc@{k}"] = acertos / len(gabarito_ids)
    rr = []
    for r, g in zip(rankings, gabarito_ids):
        ids = [i for i, _ in r[:k_mrr]]
        rr.append(1.0 / (ids.index(g) + 1) if g in ids else 0.0)
    resultado[f"mrr@{k_mrr}"] = float(np.mean(rr))
    return resultado
