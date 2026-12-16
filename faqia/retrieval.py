
import numpy as np
from numpy.typing import NDArray


def cosine_similarity(
    query_embedding: NDArray[np.float64],
    document_embeddings: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Calcula a similaridade do cosseno entre uma consulta
    e uma matriz de embeddings de documentos.

    Parameters
    ----------
    query_embedding : ndarray
        Vetor da consulta, com dimensão (D,).

    document_embeddings : ndarray
        Matriz de embeddings dos documentos, com dimensão (N, D).

    Returns
    -------
    ndarray
        Vetor de similaridades com dimensão (N,).

    Observação:
        Vetores nulos recebem similaridade zero.
    """
    query = np.asarray(query_embedding, dtype=float)
    documents = np.asarray(document_embeddings, dtype=float)

    if query.ndim != 1 or query.size == 0:
        raise ValueError("A consulta deve ser um vetor 1D não vazio.")

    if documents.ndim != 2:
        raise ValueError("Os documentos devem formar uma matriz 2D.")

    if documents.shape[1] != query.size:
        raise ValueError(
            "A dimensão dos documentos deve ser igual "
            "à dimensão da consulta."
        )

    if not np.all(np.isfinite(query)):
        raise ValueError("A consulta contém valores não finitos.")

    if not np.all(np.isfinite(documents)):
        raise ValueError("Os documentos contêm valores não finitos.")

    query_norm = np.linalg.norm(query)
    document_norms = np.linalg.norm(documents, axis=1)

    dot_products = documents @ query

    denominators = query_norm * document_norms

    similarities = np.zeros(len(documents), dtype=float)

    valid = denominators > 0

    similarities[valid] = (
        dot_products[valid] / denominators[valid]
    )

    return similarities


def rank_documents(
    query_embedding: NDArray[np.float64],
    document_embeddings: NDArray[np.float64],
    document_ids: list,
    top_k: int | None = None
) -> list[dict]:
    """
    Ordena documentos pela similaridade do cosseno com a consulta.

    Parameters
    ----------
    query_embedding : ndarray
        Vetor da consulta.

    document_embeddings : ndarray
        Matriz contendo os embeddings dos documentos.

    document_ids : list
        Identificadores dos documentos, na mesma ordem
        da matriz de embeddings.

    top_k : int, optional
        Quantidade máxima de documentos retornados.
        Se None, retorna todos.

    Returns
    -------
    list[dict]
        Lista ordenada de resultados contendo:
        document_id e score.
    """
    if top_k is not None:
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, (int, np.integer))
            or top_k <= 0
        ):
            raise ValueError("top_k deve ser um inteiro positivo.")

    documents = np.asarray(document_embeddings)

    if documents.ndim != 2:
        raise ValueError("Os documentos devem formar uma matriz 2D.")

    if len(document_ids) != len(documents):
        raise ValueError(
            "A quantidade de IDs deve corresponder "
            "à quantidade de documentos."
        )

    scores = cosine_similarity(
        query_embedding,
        documents
    )

    # Ordenação estável: empates preservam a ordem original.
    ranking = np.argsort(-scores, kind="stable")

    if top_k is not None:
        ranking = ranking[:top_k]

    results = []

    for index in ranking:
        results.append({
            "document_id": document_ids[index],
            "score": float(scores[index])
        })

    return results
