
"""Benchmark comparativo: TF-IDF e Word2Vec."""

from pathlib import Path
from time import perf_counter
import json
import platform

import numpy as np
import pandas as pd
import sklearn

from threadpoolctl import threadpool_limits

from faqia.preprocessamento import PreprocessadorTexto
from faqia.tfidf import BuscadorTFIDF
from faqia.word2vec import BuscadorWord2Vec
from faqia.word2vec_loader import load_word2vec

from faqia.evaluation import (
    evaluate_rankings,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank,
)


RAIZ = Path(__file__).resolve().parent

DATA_DIR = RAIZ / "data" / "processed"
MODEL_DIR = RAIZ / "models" / "word2vec"
RESULTS_DIR = RAIZ / "resultados"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_VALUES = (1, 3, 5)
K_MRR = 10
K_MAX = max(max(K_VALUES), K_MRR)

REPETICOES = 5
WARMUP = 20
SEED = 42

STOPWORDS_PRESERVADAS = (
    "não", "nem", "sem",
    "como", "quando", "onde",
    "qual", "quais", "quem",
    "quanto", "quantos",
    "quanta", "quantas",
)


def criar_preprocessador():

    return PreprocessadorTexto(
        backend="nltk",
        remover_acentos=False,
        lematizar=False,
        manter_stopwords=STOPWORDS_PRESERVADAS,
    )


def construir_gabarito(ids_originais):

    equivalentes = {
        622: {622, 874},
        874: {622, 874},
    }

    return [
        equivalentes.get(int(doc_id), {int(doc_id)})
        for doc_id in ids_originais
    ]


def avaliar_buscador(
    buscador,
    teste,
    gabarito,
    nome,
):

    rankings = []
    registros = []

    for posicao, (_, linha) in enumerate(
        teste.iterrows()
    ):

        consulta = linha["pergunta_alternativa"]
        relevantes = gabarito[posicao]

        resultados = buscador.buscar(
            consulta,
            k=K_MAX,
        )

        ids_recuperados = [
            int(doc_id)
            for doc_id, _ in resultados
        ]

        scores = [
            float(score)
            for _, score in resultados
        ]

        rankings.append(ids_recuperados)

        registro = {
            "abordagem": nome,
            "id_teste": int(linha["id_teste"]),
            "id_faq_original": int(linha["id_faq"]),
            "consulta": consulta,
            "ids_relevantes": json.dumps(
                sorted(relevantes)
            ),
            "ranking_ids": json.dumps(
                ids_recuperados
            ),
            "ranking_scores": json.dumps(scores),
            "n_resultados": len(ids_recuperados),
        }

        for k in K_VALUES:

            registro[f"recall@{k}"] = recall_at_k(
                ids_recuperados,
                relevantes,
                k,
            )

            registro[f"hit_rate@{k}"] = hit_rate_at_k(
                ids_recuperados,
                relevantes,
                k,
            )

        registro["rr@10"] = reciprocal_rank(
            ids_recuperados[:K_MRR],
            relevantes,
        )

        registros.append(registro)

    metricas = evaluate_rankings(
        rankings,
        gabarito,
        k_values=K_VALUES,
    )

    metricas["mrr@10"] = metricas.pop("mrr")

    return metricas, registros


def medir_latencias(
    buscador,
    consultas,
    ids_teste,
    nome,
):

    rng = np.random.default_rng(SEED)

    ordem_warmup = rng.permutation(
        len(consultas)
    )[:WARMUP]

    for indice in ordem_warmup:

        buscador.buscar(
            consultas[indice],
            k=K_MAX,
        )

    registros = []

    for repeticao in range(1, REPETICOES + 1):

        ordem = rng.permutation(len(consultas))

        for indice in ordem:

            consulta = consultas[indice]

            inicio = perf_counter()

            buscador.buscar(
                consulta,
                k=K_MAX,
            )

            latencia_ms = (
                perf_counter() - inicio
            ) * 1000

            registros.append({
                "abordagem": nome,
                "repeticao": repeticao,
                "id_teste": int(ids_teste[indice]),
                "latencia_ms": latencia_ms,
            })

        print(
            f"  Latência: repetição "
            f"{repeticao}/{REPETICOES}"
        )

    tempos = np.array([
        registro["latencia_ms"]
        for registro in registros
    ])

    metricas = {
        "n_medicoes_latencia": len(tempos),
        "lat_media_ms": float(np.mean(tempos)),
        "lat_std_ms": float(np.std(tempos)),
        "lat_p50_ms": float(np.percentile(tempos, 50)),
        "lat_p95_ms": float(np.percentile(tempos, 95)),
        "lat_p99_ms": float(np.percentile(tempos, 99)),
        "lat_min_ms": float(np.min(tempos)),
        "lat_max_ms": float(np.max(tempos)),
        "qps_sequencial": float(
            1000 / np.mean(tempos)
        ),
    }

    return metricas, registros


def main():

    print("Carregando dataset...")

    faq = pd.read_csv(DATA_DIR / "faq_base.csv")
    teste = pd.read_csv(DATA_DIR / "faq_teste.csv")

    perguntas = faq["pergunta"].tolist()
    ids_faq = faq["id_faq"].astype(int).tolist()

    consultas = teste[
        "pergunta_alternativa"
    ].tolist()

    ids_teste = teste[
        "id_teste"
    ].astype(int).tolist()

    ids_originais = teste[
        "id_faq"
    ].astype(int).tolist()

    gabarito = construir_gabarito(ids_originais)

    # Validações básicas do conjunto experimental.
    assert len(faq) == 898
    assert len(teste) == 898

    assert faq["pergunta"].notna().all()
    assert teste["pergunta_alternativa"].notna().all()

    assert len(set(ids_faq)) == len(ids_faq)
    assert len(set(ids_teste)) == len(ids_teste)

    ids_disponiveis = set(ids_faq)

    assert all(
        relevantes <= ids_disponiveis
        for relevantes in gabarito
    )

    print(f"Perguntas canônicas: {len(faq)}")
    print(f"Consultas alternativas: {len(teste)}")

    print(
        "Consultas com múltiplos documentos relevantes:",
        sum(len(r) > 1 for r in gabarito),
    )

    print("\nCarregando modelo Word2Vec...")

    inicio = perf_counter()

    embeddings = load_word2vec(MODEL_DIR)

    tempo_carregamento_ms = (
        perf_counter() - inicio
    ) * 1000

    print(
        f"Carregamento: "
        f"{tempo_carregamento_ms:.2f} ms"
    )

    abordagens = [
        (
            "TF-IDF",
            BuscadorTFIDF(
                preprocessador=criar_preprocessador(),
                analyzer="word",
                ngram_range=(1, 1),
                sublinear_tf=False,
                min_df=1,
            ),
        ),
        (
            "Word2Vec Mean",
            BuscadorWord2Vec(
                embeddings=embeddings,
                preprocessador=criar_preprocessador(),
                metodo="mean",
            ),
        ),
        (
            "Word2Vec IDF",
            BuscadorWord2Vec(
                embeddings=embeddings,
                preprocessador=criar_preprocessador(),
                metodo="weighted",
            ),
        ),
    ]

    resultados = []
    rankings_detalhados = []
    latencias_individuais = []

    # Controla o paralelismo das bibliotecas numéricas.
    with threadpool_limits(limits=1):

        for nome, buscador in abordagens:

            print("\n" + "=" * 65)
            print(f"ABORDAGEM: {nome}")
            print("=" * 65)

            print("Construindo índice...")

            inicio = perf_counter()

            buscador.fit(perguntas, ids_faq)

            tempo_indice_ms = (
                perf_counter() - inicio
            ) * 1000

            print("Avaliando eficácia...")

            qualidade, registros_ranking = (
                avaliar_buscador(
                    buscador,
                    teste,
                    gabarito,
                    nome,
                )
            )

            rankings_detalhados.extend(
                registros_ranking
            )

            print("Avaliando latência...")

            eficiencia, registros_latencia = (
                medir_latencias(
                    buscador,
                    consultas,
                    ids_teste,
                    nome,
                )
            )

            latencias_individuais.extend(
                registros_latencia
            )

            n_validos = getattr(
                buscador,
                "n_documentos_validos",
                len(faq),
            )

            n_nulos = getattr(
                buscador,
                "n_documentos_nulos",
                0,
            )

            # TF-IDF: verifica linhas esparsas nulas.
            if nome == "TF-IDF":

                n_nulos = int(np.sum(
                    buscador.matriz.getnnz(axis=1) == 0
                ))

                n_validos = len(faq) - n_nulos

            resultado = {
                "abordagem": nome,
                "n_faq": len(faq),
                "n_consultas": len(teste),
                "n_documentos_validos": n_validos,
                "n_documentos_nulos": n_nulos,
                "n_rankings_vazios": sum(
                    r["n_resultados"] == 0
                    for r in registros_ranking
                ),
                **qualidade,
                "prep_indice_ms": (
                    buscador.tempo_prep_indice_s * 1000
                ),
                "fit_ms": (
                    buscador.tempo_fit_s * 1000
                ),
                "indice_total_ms": tempo_indice_ms,
                **eficiencia,
            }

            resultados.append(resultado)

            print("\nResultados de eficácia:")

            for metrica, valor in qualidade.items():
                print(f"  {metrica}: {valor:.6f}")

            print(
                f"\nLatência média: "
                f"{eficiencia['lat_media_ms']:.6f} ms"
            )

            print(
                f"Latência P95: "
                f"{eficiencia['lat_p95_ms']:.6f} ms"
            )

    df = pd.DataFrame(resultados)

    df.to_csv(
        RESULTS_DIR / "benchmark_comparativo.csv",
        index=False,
        encoding="utf-8",
    )

    pd.DataFrame(rankings_detalhados).to_csv(
        RESULTS_DIR / "rankings_detalhados.csv",
        index=False,
        encoding="utf-8",
    )

    pd.DataFrame(latencias_individuais).to_csv(
        RESULTS_DIR / "latencias_individuais.csv",
        index=False,
        encoding="utf-8",
    )

    metadados = {
        "python": platform.python_version(),
        "sistema_operacional": platform.platform(),
        "processador": platform.processor(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "threads_bibliotecas_numericas": 1,
        "modelo": "NILC Word2Vec Skip-gram 100d",
        "dimensionalidade": embeddings.vector_size,
        "vocabulario_word2vec": len(embeddings),
        "carregamento_word2vec_ms": tempo_carregamento_ms,
        "backend": "nltk",
        "remover_acentos": False,
        "lematizar": False,
        "stopwords_preservadas": STOPWORDS_PRESERVADAS,
        "repeticoes": REPETICOES,
        "warmup": WARMUP,
        "seed": SEED,
        "k_values": K_VALUES,
        "k_mrr": K_MRR,
        "k_busca": K_MAX,
        "ids_equivalentes": [622, 874],
    }

    with (
        RESULTS_DIR / "metadados_experimento.json"
    ).open("w", encoding="utf-8") as arquivo:

        json.dump(
            metadados,
            arquivo,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("RESULTADOS CONSOLIDADOS")
    print("=" * 65)

    print(df.round(6).to_string(index=False))

    print("\nResultados salvos em:")
    print(RESULTS_DIR)


if __name__ == "__main__":
    main()
