
"""Recuperação semântica de FAQs utilizando Word2Vec."""

from time import perf_counter

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from faqia.sentence_embedding import (
    mean_embedding,
    weighted_embedding,
)

from faqia.retrieval import rank_documents


class BuscadorWord2Vec:

    def __init__(
        self,
        embeddings,
        preprocessador,
        metodo="mean",
    ):
        if metodo not in ("mean", "weighted"):
            raise ValueError(
                "Utilize 'mean' ou 'weighted'."
            )

        self.embeddings = embeddings
        self.preprocessador = preprocessador
        self.metodo = metodo

        self.idf_weights = {}
        self.idf_oov = None

        self.ids = []
        self.matriz = None

        self.n_documentos = 0
        self.n_documentos_validos = 0
        self.n_documentos_nulos = 0

        self.tempo_prep_indice_s = 0.0
        self.tempo_fit_s = 0.0

    def _representar(self, tokens):

        if self.metodo == "mean":
            return mean_embedding(
                tokens,
                self.embeddings,
            )

        pesos = {
            token: self.idf_weights.get(
                token,
                self.idf_oov,
            )
            for token in tokens
            if token in self.embeddings
        }

        return weighted_embedding(
            tokens,
            self.embeddings,
            pesos,
        )

    def fit(self, textos, ids):

        textos = list(textos)
        ids = list(ids)

        if not textos:
            raise ValueError(
                "A base de FAQs não pode estar vazia."
            )

        if len(textos) != len(ids):
            raise ValueError(
                "Quantidade incompatível de textos e IDs."
            )

        if len(set(ids)) != len(ids):
            raise ValueError("IDs duplicados.")

        inicio = perf_counter()

        documentos_tokens = [
            self.preprocessador.tokens(texto)
            for texto in textos
        ]

        self.tempo_prep_indice_s = (
            perf_counter() - inicio
        )

        inicio = perf_counter()

        self.n_documentos = len(textos)

        if self.metodo == "weighted":

            corpus = [
                " ".join(tokens)
                for tokens in documentos_tokens
            ]

            vectorizer = TfidfVectorizer(
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False,
                smooth_idf=True,
            )

            vectorizer.fit(corpus)

            self.idf_weights = dict(
                zip(
                    vectorizer.get_feature_names_out(),
                    vectorizer.idf_,
                )
            )

            self.idf_oov = (
                np.log(1 + self.n_documentos) + 1
            )

        matriz = np.vstack([
            self._representar(tokens)
            for tokens in documentos_tokens
        ])

        # Exclui vetores nulos apenas do índice
        # recuperável, não do conjunto de avaliação.
        validos = np.linalg.norm(
            matriz,
            axis=1,
        ) > 0

        self.matriz = matriz[validos]

        self.ids = [
            doc_id
            for doc_id, valido in zip(ids, validos)
            if valido
        ]

        self.n_documentos_validos = len(self.ids)

        self.n_documentos_nulos = (
            self.n_documentos
            - self.n_documentos_validos
        )

        self.tempo_fit_s = (
            perf_counter() - inicio
        )

        return self

    def buscar(self, consulta, k=5):

        if self.matriz is None:
            raise RuntimeError(
                "Execute fit() antes de buscar."
            )

        if (
            isinstance(k, bool)
            or not isinstance(k, (int, np.integer))
            or k <= 0
        ):
            raise ValueError(
                "k deve ser um inteiro positivo."
            )

        tokens = self.preprocessador.tokens(
            consulta
        )

        query_vector = self._representar(tokens)

        if np.linalg.norm(query_vector) == 0:
            return []

        if not self.ids:
            return []

        ranking = rank_documents(
            query_embedding=query_vector,
            document_embeddings=self.matriz,
            document_ids=self.ids,
            top_k=k,
        )

        return [
            (item["document_id"], item["score"])
            for item in ranking
        ]

    def buscar_lote(self, consultas, k=5):

        return [
            self.buscar(consulta, k=k)
            for consulta in consultas
        ]
