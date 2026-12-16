
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from benchmark_comparativo import (
    criar_preprocessador,
    construir_gabarito,
    avaliar_buscador,
)

from faqia.tfidf import BuscadorTFIDF
from faqia.word2vec import BuscadorWord2Vec
from faqia.word2vec_loader import load_word2vec


RAIZ = Path(__file__).resolve().parent

DATA_DIR = RAIZ / "data" / "processed"
MODEL_DIR = RAIZ / "models" / "word2vec"

CENARIO_DIR = DATA_DIR / "cenario_semantico"
RESULTS_DIR = RAIZ / "resultados" / "cenario_semantico"

N_FAQ = 898
N_AMOSTRA = 100

METRICAS = [
    "recall@1",
    "hit_rate@1",
    "recall@3",
    "hit_rate@3",
    "recall@5",
    "hit_rate@5",
    "mrr@10",
]


def carregar_datasets():
    faq = pd.read_csv(
        DATA_DIR / "faq_base.csv",
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    cenario_a = pd.read_csv(
        CENARIO_DIR / "cenario_a_regras.csv",
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    caminho_b = (
            CENARIO_DIR / "cenario_b_semantico_validado.csv"
    )

    cenario_b = pd.read_csv(
        caminho_b,
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    return faq, cenario_a, cenario_b


def validar_datasets(faq, a, b):
    if len(faq) != N_FAQ:
        raise ValueError("Quantidade inesperada de FAQs.")

    if not faq["id_faq"].is_unique:
        raise ValueError("IDs duplicados na base de FAQs.")

    if len(a) != N_AMOSTRA or len(b) != N_AMOSTRA:
        raise ValueError("Quantidade inesperada de consultas.")

    for nome, df in [("A", a), ("B", b)]:
        if not df["id_amostra"].is_unique:
            raise ValueError(
                f"IDs de amostra duplicados no cenário {nome}."
            )

        if set(df["id_amostra"]) != set(
            range(1, N_AMOSTRA + 1)
        ):
            raise ValueError(
                f"IDs de amostra inválidos no cenário {nome}."
            )

        if not set(df["id_faq"]).issubset(
            set(faq["id_faq"])
        ):
            raise ValueError(
                f"FAQ inexistente no cenário {nome}."
            )

        if df["pergunta_alternativa"].str.strip().eq("").any():
            raise ValueError(
                f"Consulta vazia no cenário {nome}."
            )

    a = a.sort_values("id_amostra").reset_index(drop=True)
    b = b.sort_values("id_amostra").reset_index(drop=True)

    colunas_pareamento = [
        "id_amostra",
        "id_teste_original",
        "id_faq",
        "pergunta_original",
    ]

    for coluna in colunas_pareamento:
        if not a[coluna].equals(b[coluna]):
            raise ValueError(
                f"Pareamento incorreto na coluna {coluna}."
            )

    if not b["status_validacao"].eq("aprovada").all():
        raise ValueError(
            "Existem paráfrases sem aprovação humana."
        )

    canonicas = faq.set_index("id_faq")["pergunta"]

    for df in [a, b]:
        esperadas = df["id_faq"].map(canonicas)

        if not esperadas.equals(df["pergunta_original"]):
            raise ValueError(
                "Perguntas originais incompatíveis com a FAQ."
            )

    return a, b


def preparar_consultas(df):
    teste = df.copy()

    # Identificador comum aos dois cenários.
    teste["id_teste"] = teste["id_amostra"]

    return teste


def salvar_csv(df, nome):
    caminho = RESULTS_DIR / nome

    df.to_csv(
        caminho,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Arquivo salvo: {nome}")


def calcular_variacoes(resumo):
    registros = []

    for abordagem, grupo in resumo.groupby(
        "abordagem", sort=False
    ):
        a = grupo.loc[
            grupo["cenario"] == "A_regras"
        ].iloc[0]

        b = grupo.loc[
            grupo["cenario"] == "B_semantico"
        ].iloc[0]

        for metrica in METRICAS:
            valor_a = float(a[metrica])
            valor_b = float(b[metrica])

            delta = valor_b - valor_a

            retencao = (
                100 * valor_b / valor_a
                if valor_a > 0
                else np.nan
            )

            registros.append({
                "abordagem": abordagem,
                "metrica": metrica,
                "cenario_a": valor_a,
                "cenario_b": valor_b,
                "delta_b_menos_a": delta,
                "delta_pp": 100 * delta,
                "retencao_desempenho_pct": retencao,
            })

    return pd.DataFrame(registros)


def comparar_consultas(rankings):
    a = rankings.loc[
        rankings["cenario"] == "A_regras"
    ].copy()

    b = rankings.loc[
        rankings["cenario"] == "B_semantico"
    ].copy()

    pareado = a.merge(
        b,
        on=["abordagem", "id_teste"],
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )

    if len(pareado) != 3 * N_AMOSTRA:
        raise ValueError("Pareamento incompleto dos rankings.")

    if not pareado["id_faq_original_a"].equals(
        pareado["id_faq_original_b"]
    ):
        raise ValueError("Gabaritos incompatíveis.")

    for metrica in [
        "recall@1",
        "hit_rate@1",
        "recall@3",
        "hit_rate@3",
        "recall@5",
        "hit_rate@5",
        "rr@10",
    ]:
        pareado[f"delta_{metrica}"] = (
            pareado[f"{metrica}_b"]
            - pareado[f"{metrica}_a"]
        )

    return pareado


def mcnemar_exato(acertos_a, acertos_b):
    a = np.asarray(acertos_a, dtype=bool)
    b = np.asarray(acertos_b, dtype=bool)

    ambos_corretos = int(np.sum(a & b))
    apenas_a = int(np.sum(a & ~b))
    apenas_b = int(np.sum(~a & b))
    ambos_incorretos = int(np.sum(~a & ~b))

    discordantes = apenas_a + apenas_b

    p_valor = (
        binomtest(
            apenas_a,
            discordantes,
            p=0.5,
            alternative="two-sided",
        ).pvalue
        if discordantes > 0
        else 1.0
    )

    return {
        "n_consultas": len(a),
        "ambos_corretos": ambos_corretos,
        "apenas_a": apenas_a,
        "apenas_b": apenas_b,
        "ambos_incorretos": ambos_incorretos,
        "p_valor": p_valor,
    }


def testar_diferencas_cenarios(pareado):
    registros = []

    for abordagem, grupo in pareado.groupby(
        "abordagem", sort=False
    ):
        resultado = mcnemar_exato(
            grupo["hit_rate@1_a"],
            grupo["hit_rate@1_b"],
        )

        registros.append({
            "abordagem": abordagem,
            **resultado,
        })

    df = pd.DataFrame(registros)

    df["p_valor_bonferroni"] = (
        df["p_valor"] * len(df)
    ).clip(upper=1.0)

    df["significativo_5pct"] = (
        df["p_valor_bonferroni"] < 0.05
    )

    return df


def comparar_metodos_cenario_b(rankings):
    b = rankings.loc[
        rankings["cenario"] == "B_semantico"
    ]

    matriz = b.pivot(
        index="id_teste",
        columns="abordagem",
        values="hit_rate@1",
    )

    pares = [
        ("TF-IDF", "Word2Vec Mean"),
        ("TF-IDF", "Word2Vec IDF"),
        ("Word2Vec Mean", "Word2Vec IDF"),
    ]

    registros = []

    for metodo_a, metodo_b in pares:
        resultado = mcnemar_exato(
            matriz[metodo_a],
            matriz[metodo_b],
        )

        registros.append({
            "metodo_a": metodo_a,
            "metodo_b": metodo_b,
            **resultado,
        })

    df = pd.DataFrame(registros)

    df["p_valor_bonferroni"] = (
        df["p_valor"] * len(df)
    ).clip(upper=1.0)

    df["significativo_5pct"] = (
        df["p_valor_bonferroni"] < 0.05
    )

    return df


def main():
    print("=" * 65)
    print("BENCHMARK COMPARATIVO DOS CENÁRIOS A E B")
    print("=" * 65)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nCarregando datasets...")

    faq, a, b = carregar_datasets()
    a, b = validar_datasets(faq, a, b)

    print(f"Base de FAQs: {len(faq)}")
    print(f"Cenário A: {len(a)}")
    print(f"Cenário B: {len(b)}")
    print("Pareamento validado com sucesso.")

    cenarios = {
        "A_regras": preparar_consultas(a),
        "B_semantico": preparar_consultas(b),
    }

    textos = faq["pergunta"].tolist()
    ids = faq["id_faq"].tolist()

    print("\nCarregando Word2Vec...")

    embeddings = load_word2vec(MODEL_DIR)

    print(f"Vocabulário: {len(embeddings)}")
    print(f"Dimensão: {embeddings.vector_size}")

    buscadores = {
        "TF-IDF": BuscadorTFIDF(
            preprocessador=criar_preprocessador(),
            analyzer="word",
            ngram_range=(1, 1),
            sublinear_tf=False,
            min_df=1,
        ),
        "Word2Vec Mean": BuscadorWord2Vec(
            embeddings=embeddings,
            preprocessador=criar_preprocessador(),
            metodo="mean",
        ),
        "Word2Vec IDF": BuscadorWord2Vec(
            embeddings=embeddings,
            preprocessador=criar_preprocessador(),
            metodo="weighted",
        ),
    }

    resultados = []
    rankings = []

    with threadpool_limits(limits=1):

        for nome, buscador in buscadores.items():

            print("\n" + "=" * 65)
            print(f"ABORDAGEM: {nome}")
            print("=" * 65)

            print("Construindo índice...")

            # O índice é construído uma única vez por método.
            buscador.fit(textos, ids)

            for cenario, teste in cenarios.items():

                print(f"\nAvaliando {cenario}...")

                gabarito = construir_gabarito(
                    teste["id_faq"].tolist()
                )

                metricas, detalhes = avaliar_buscador(
                    buscador,
                    teste,
                    gabarito,
                    nome,
                )

                detalhes = pd.DataFrame(detalhes)
                detalhes["cenario"] = cenario

                rankings.append(detalhes)

                resultados.append({
                    "abordagem": nome,
                    "cenario": cenario,
                    "n_faq": len(faq),
                    "n_consultas": len(teste),
                    **metricas,
                })

                for metrica in METRICAS:
                    print(
                        f"{metrica}: "
                        f"{metricas[metrica]:.6f}"
                    )

    resumo = pd.DataFrame(resultados)

    rankings_df = pd.concat(
        rankings,
        ignore_index=True,
    )

    if len(rankings_df) != 600:
        raise ValueError(
            "Quantidade inesperada de rankings."
        )

    variacoes = calcular_variacoes(resumo)

    pareado = comparar_consultas(rankings_df)

    testes_cenarios = testar_diferencas_cenarios(
        pareado
    )

    testes_metodos = comparar_metodos_cenario_b(
        rankings_df
    )

    print("\n=== RESULTADOS CONSOLIDADOS ===")
    print(resumo.to_string(index=False))

    print("\n=== VARIAÇÕES DE DESEMPENHO ===")
    print(variacoes.to_string(index=False))

    print("\n=== MCNEMAR: CENÁRIO A VS. B ===")
    print(testes_cenarios.to_string(index=False))

    print("\n=== MCNEMAR: MÉTODOS NO CENÁRIO B ===")
    print(testes_metodos.to_string(index=False))

    print("\nSalvando resultados...")

    salvar_csv(
        resumo,
        "benchmark_cenarios.csv",
    )

    salvar_csv(
        rankings_df,
        "rankings_cenarios.csv",
    )

    salvar_csv(
        variacoes,
        "variacao_desempenho_cenarios.csv",
    )

    salvar_csv(
        pareado,
        "comparacao_pareada_cenarios.csv",
    )

    salvar_csv(
        testes_cenarios,
        "mcnemar_cenarios.csv",
    )

    salvar_csv(
        testes_metodos,
        "mcnemar_metodos_cenario_b.csv",
    )

    metadados = {
        "n_faq": N_FAQ,
        "n_consultas_por_cenario": N_AMOSTRA,
        "n_rankings": len(rankings_df),
        "cenarios": list(cenarios.keys()),
        "abordagens": list(buscadores.keys()),
        "modelo": "NILC Word2Vec Skip-gram 100d",
        "dimensao_embeddings": embeddings.vector_size,
        "tamanho_vocabulario": len(embeddings),
        "k_values": [1, 3, 5],
        "k_mrr": 10,
        "threads": 1,
        "ids_amostra": a["id_amostra"].tolist(),
        "ids_faq_amostra": a["id_faq"].tolist(),
        "validacao_humana": True,
        "medicao_latencia": False,
        "indice_compartilhado_entre_cenarios": True,
        "teste_estatistico": "McNemar exato bilateral",
        "correcao_comparacoes_multiplas": "Bonferroni",
        "metrica_teste_estatistico": "Hit Rate@1",
        "alpha": 0.05,
    }

    caminho_metadados = (
        RESULTS_DIR / "metadados_benchmark_cenarios.json"
    )

    with caminho_metadados.open(
        "w", encoding="utf-8"
    ) as arquivo:
        json.dump(
            metadados,
            arquivo,
            ensure_ascii=False,
            indent=4,
        )

    print(
        "Arquivo salvo: "
        "metadados_benchmark_cenarios.json"
    )

    print("\n" + "=" * 65)
    print("BENCHMARK DOS CENÁRIOS CONCLUÍDO")
    print("=" * 65)
    print(f"Resultados disponíveis em:\n{RESULTS_DIR}")


if __name__ == "__main__":
    main()
