
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from faqia.retrieval import rank_documents
from faqia.sentence_embedding import (
    EmbeddingTable,
    mean_embedding,
    weighted_embedding,
)


RepresentationMethod = Literal["mean", "weighted"]


def retrieve_faqs(
    query_tokens: Sequence[str],
    faq_tokens: Sequence[Sequence[str]],
    faq_ids: Sequence[str],
    embeddings: EmbeddingTable,
    method: RepresentationMethod = "mean",
    idf_weights: Mapping[str, float] | None = None,
    top_k: int | None = None,
) -> list[dict]:
    if not faq_tokens:
        raise ValueError("A base de FAQs não pode estar vazia.")

    if len(faq_tokens) != len(faq_ids):
        raise ValueError(
            "A quantidade de IDs deve corresponder "
            "à quantidade de FAQs."
        )

    if method not in ("mean", "weighted"):
        raise ValueError(
            "Método inválido. Utilize 'mean' ou 'weighted'."
        )

    if method == "weighted" and idf_weights is None:
        raise ValueError(
            "Os pesos IDF são obrigatórios para o método weighted."
        )

    if method == "mean":
        query_vector = mean_embedding(query_tokens, embeddings)

        faq_vectors = [
            mean_embedding(tokens, embeddings)
            for tokens in faq_tokens
        ]

    else:
        query_vector = weighted_embedding(
            query_tokens, embeddings, idf_weights
        )

        faq_vectors = [
            weighted_embedding(tokens, embeddings, idf_weights)
            for tokens in faq_tokens
        ]

    document_matrix = np.vstack(faq_vectors)

    return rank_documents(
        query_embedding=query_vector,
        document_embeddings=document_matrix,
        document_ids=list(faq_ids),
        top_k=top_k,
    )
