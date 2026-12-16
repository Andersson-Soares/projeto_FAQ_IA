
from collections.abc import Collection, Sequence
from typing import Hashable

import numpy as np


DocumentID = Hashable


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k deve ser um inteiro positivo.")


def _validate_relevant_ids(relevant_ids: Collection[DocumentID]) -> set:
    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("Deve existir ao menos um documento relevante.")

    return relevant


def recall_at_k(
    retrieved_ids: Sequence[DocumentID],
    relevant_ids: Collection[DocumentID],
    k: int
) -> float:
    _validate_k(k)
    relevant = _validate_relevant_ids(relevant_ids)

    retrieved = set(retrieved_ids[:k])

    return len(retrieved & relevant) / len(relevant)


def hit_rate_at_k(
    retrieved_ids: Sequence[DocumentID],
    relevant_ids: Collection[DocumentID],
    k: int
) -> float:
    _validate_k(k)
    relevant = _validate_relevant_ids(relevant_ids)

    retrieved = retrieved_ids[:k]

    return float(any(doc_id in relevant for doc_id in retrieved))


def reciprocal_rank(
    retrieved_ids: Sequence[DocumentID],
    relevant_ids: Collection[DocumentID]
) -> float:
    relevant = _validate_relevant_ids(relevant_ids)

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def evaluate_rankings(
    rankings: Sequence[Sequence[DocumentID]],
    relevant_documents: Sequence[Collection[DocumentID]],
    k_values: Sequence[int] = (1, 3, 5)
) -> dict[str, float]:
    if not rankings:
        raise ValueError("A lista de rankings não pode estar vazia.")

    if len(rankings) != len(relevant_documents):
        raise ValueError(
            "Deve existir um conjunto de documentos relevantes "
            "para cada consulta."
        )

    if not k_values:
        raise ValueError("A lista de valores de k não pode estar vazia.")

    for k in k_values:
        _validate_k(k)

    results = {}

    for k in k_values:
        recalls = [
            recall_at_k(ranking, relevant, k)
            for ranking, relevant in zip(rankings, relevant_documents)
        ]

        hit_rates = [
            hit_rate_at_k(ranking, relevant, k)
            for ranking, relevant in zip(rankings, relevant_documents)
        ]

        results[f"recall@{k}"] = float(np.mean(recalls))
        results[f"hit_rate@{k}"] = float(np.mean(hit_rates))

    reciprocal_ranks = [
        reciprocal_rank(ranking, relevant)
        for ranking, relevant in zip(rankings, relevant_documents)
    ]

    results["mrr"] = float(np.mean(reciprocal_ranks))

    return results
