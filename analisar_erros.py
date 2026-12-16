
"""Análise diagnóstica dos resultados de recuperação de FAQ."""

from pathlib import Path
from collections import Counter
from itertools import combinations
import json

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer

from faqia.preprocessamento import PreprocessadorTexto
from faqia.word2vec_loader import load_word2vec


# ============================================================
# CONFIGURAÇÕES
# ============================================================

RAIZ = Path(__file__).resolve().parent

DATA_DIR = RAIZ / "data" / "processed"
MODEL_DIR = RAIZ / "models" / "word2vec"
RESULTS_DIR = RAIZ / "resultados"
OUTPUT_DIR = RESULTS_DIR / "analise_erros"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METODOS = (
    "TF-IDF",
    "Word2Vec Mean",
    "Word2Vec IDF",
)

STOPWORDS_PRESERVADAS = (
    "não", "nem", "sem",
    "como", "quando", "onde",
    "qual", "quais", "quem",
    "quanto", "quantos",
    "quanta", "quantas",
)


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def salvar_csv(df, nome):

    caminho = OUTPUT_DIR / nome

    df.to_csv(
        caminho,
        index=False,
        encoding="utf-8",
    )

    print(f"Arquivo salvo: {nome}")


def jaccard(tokens_a, tokens_b):

    conjunto_a = set(tokens_a)
    conjunto_b = set(tokens_b)

    uniao = conjunto_a | conjunto_b

    if not uniao:
        return np.nan

    intersecao = conjunto_a & conjunto_b

    return len(intersecao) / len(uniao)


def calcular_oov(tokens, embeddings):

    desconhecidos = [
        token
        for token in tokens
        if token not in embeddings
    ]

    quantidade = len(desconhecidos)

    taxa = (
        quantidade / len(tokens)
        if tokens else np.nan
    )

    return desconhecidos, quantidade, taxa


def posicao_relevante(ranking, relevantes):

    for posicao, doc_id in enumerate(
        ranking,
        start=1,
    ):

        if doc_id in relevantes:
            return posicao

    return None


def criar_preprocessador():

    return PreprocessadorTexto(
        backend="nltk",
        remover_acentos=False,
        lematizar=False,
        manter_stopwords=STOPWORDS_PRESERVADAS,
    )


# ============================================================
# ANÁLISE 1 — COMPARAÇÃO PAREADA
# ============================================================

def analisar_acertos_pareados(rankings):

    tabela = rankings.pivot(
        index="id_teste",
        columns="abordagem",
        values="hit_rate@1",
    )

    tabela = tabela[list(METODOS)]

    if tabela.isna().any().any():
        raise ValueError(
            "Existem consultas sem resultados "
            "para algum dos métodos."
        )

    tabela = tabela.astype(int)

    intersecoes = (
        tabela.groupby(list(METODOS))
        .size()
        .reset_index(name="n_consultas")
    )

    intersecoes["percentual"] = (
        intersecoes["n_consultas"]
        / len(tabela)
        * 100
    )

    comparacoes = []

    for metodo_a, metodo_b in combinations(
        METODOS,
        2,
    ):

        a = tabela[metodo_a]
        b = tabela[metodo_b]

        ambos_acertam = int(
            ((a == 1) & (b == 1)).sum()
        )

        apenas_a = int(
            ((a == 1) & (b == 0)).sum()
        )

        apenas_b = int(
            ((a == 0) & (b == 1)).sum()
        )

        ambos_erram = int(
            ((a == 0) & (b == 0)).sum()
        )

        comparacoes.append({
            "metodo_a": metodo_a,
            "metodo_b": metodo_b,
            "ambos_acertam": ambos_acertam,
            "apenas_a_acerta": apenas_a,
            "apenas_b_acerta": apenas_b,
            "ambos_erram": ambos_erram,
            "diferenca_hit_rate_pp": (
                (a.mean() - b.mean()) * 100
            ),
        })

    return (
        tabela,
        intersecoes,
        pd.DataFrame(comparacoes),
    )


# ============================================================
# ANÁLISE 2 — CARACTERÍSTICAS DAS CONSULTAS
# ============================================================

def analisar_consultas(
    faq,
    teste,
    embeddings,
    preprocessador,
):

    perguntas_por_id = dict(zip(
        faq["id_faq"],
        faq["pergunta"],
    ))

    documentos_tokens = [
        preprocessador.tokens(texto)
        for texto in faq["pergunta"]
    ]

    # Ajusta IDF exclusivamente sobre a base canônica.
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

    idf_weights = dict(zip(
        vectorizer.get_feature_names_out(),
        vectorizer.idf_,
    ))

    idf_ausente = np.log(1 + len(faq)) + 1

    registros = []

    for _, linha in teste.iterrows():

        id_faq = int(linha["id_faq"])

        original = perguntas_por_id[id_faq]

        alternativa = linha[
            "pergunta_alternativa"
        ]

        tokens_original = preprocessador.tokens(
            original
        )

        tokens_alternativa = preprocessador.tokens(
            alternativa
        )

        oov_original, n_oov_original, taxa_original = (
            calcular_oov(
                tokens_original,
                embeddings,
            )
        )

        oov_alternativa, n_oov_alternativa, taxa_alt = (
            calcular_oov(
                tokens_alternativa,
                embeddings,
            )
        )

        # Diferença de multiconjuntos:
        # preserva ocorrências repetidas.
        introduzidos = list((
            Counter(tokens_alternativa)
            - Counter(tokens_original)
        ).elements())

        removidos = list((
            Counter(tokens_original)
            - Counter(tokens_alternativa)
        ).elements())

        introduzidos_conhecidos = [
            token
            for token in introduzidos
            if token in embeddings
        ]

        introduzidos_sem_idf = [
            token
            for token in introduzidos_conhecidos
            if token not in idf_weights
        ]

        pesos_introduzidos = [
            float(idf_weights.get(
                token,
                idf_ausente,
            ))
            for token in introduzidos_conhecidos
        ]

        pesos_consulta = [
            float(idf_weights.get(
                token,
                idf_ausente,
            ))
            for token in tokens_alternativa
            if token in embeddings
        ]

        soma_pesos = sum(pesos_consulta)

        proporcao_pesos_introduzidos = (
            sum(pesos_introduzidos) / soma_pesos
            if soma_pesos > 0
            else np.nan
        )

        registros.append({

            "id_teste": int(linha["id_teste"]),
            "id_faq": id_faq,

            "pergunta_original": original,
            "pergunta_alternativa": alternativa,

            "jaccard": jaccard(
                tokens_original,
                tokens_alternativa,
            ),

            "n_tokens_original": len(
                tokens_original
            ),

            "n_tokens_alternativa": len(
                tokens_alternativa
            ),

            "n_oov_original": n_oov_original,
            "n_oov_alternativa": n_oov_alternativa,

            "taxa_oov_original": taxa_original,
            "taxa_oov_alternativa": taxa_alt,

            "original_totalmente_oov": int(
                bool(tokens_original)
                and n_oov_original
                == len(tokens_original)
            ),

            "alternativa_totalmente_oov": int(
                bool(tokens_alternativa)
                and n_oov_alternativa
                == len(tokens_alternativa)
            ),

            "tokens_oov_original": json.dumps(
                oov_original,
                ensure_ascii=False,
            ),

            "tokens_oov_alternativa": json.dumps(
                oov_alternativa,
                ensure_ascii=False,
            ),

            "tokens_introduzidos": json.dumps(
                introduzidos,
                ensure_ascii=False,
            ),

            "tokens_removidos": json.dumps(
                removidos,
                ensure_ascii=False,
            ),

            "n_tokens_introduzidos": len(
                introduzidos
            ),

            "n_tokens_introduzidos_sem_idf": len(
                introduzidos_sem_idf
            ),

            "tokens_introduzidos_sem_idf": json.dumps(
                introduzidos_sem_idf,
                ensure_ascii=False,
            ),

            "idf_medio_introduzidos": (
                float(np.mean(pesos_introduzidos))
                if pesos_introduzidos
                else np.nan
            ),

            "idf_maximo_introduzidos": (
                float(np.max(pesos_introduzidos))
                if pesos_introduzidos
                else np.nan
            ),

            "proporcao_pesos_introduzidos": (
                proporcao_pesos_introduzidos
            ),
        })

    df_idf = pd.DataFrame({
        "token": list(idf_weights.keys()),
        "idf": list(idf_weights.values()),
    }).sort_values(
        "idf",
        ascending=False,
    )

    return pd.DataFrame(registros), df_idf


# ============================================================
# ANÁLISE 3 — CARACTERÍSTICAS DOS ACERTOS E FALHAS
# ============================================================

def analisar_caracteristicas(
    rankings,
    caracteristicas,
):

    dados = rankings.merge(
        caracteristicas,
        on="id_teste",
        validate="many_to_one",
    )

    dados["acerto_top1"] = (
        dados["hit_rate@1"].astype(int)
    )

    resumo = (
        dados.groupby([
            "abordagem",
            "acerto_top1",
        ])
        .agg(
            n_consultas=("id_teste", "size"),

            jaccard_medio=("jaccard", "mean"),

            jaccard_mediano=("jaccard", "median"),

            taxa_oov_original_media=(
                "taxa_oov_original",
                "mean",
            ),

            taxa_oov_alternativa_media=(
                "taxa_oov_alternativa",
                "mean",
            ),

            n_original_totalmente_oov=(
                "original_totalmente_oov",
                "sum",
            ),

            idf_medio_introduzidos=(
                "idf_medio_introduzidos",
                "mean",
            ),

            proporcao_media_pesos_introduzidos=(
                "proporcao_pesos_introduzidos",
                "mean",
            ),
        )
        .reset_index()
    )

    return dados, resumo


# ============================================================
# ANÁLISE 4 — DESEMPENHO POR SOBREPOSIÇÃO LEXICAL
# ============================================================

def analisar_faixas_jaccard(dados):

    dados = dados.copy()

    dados["faixa_jaccard"] = pd.cut(
        dados["jaccard"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=[
            "0.00-0.25",
            "0.25-0.50",
            "0.50-0.75",
            "0.75-1.00",
        ],
        include_lowest=True,
    )

    resumo = (
        dados.groupby(
            ["abordagem", "faixa_jaccard"],
            observed=True,
        )
        .agg(
            n_consultas=("id_teste", "size"),
            jaccard_medio=("jaccard", "mean"),
            hit_rate_top1=("hit_rate@1", "mean"),
            hit_rate_top3=("hit_rate@3", "mean"),
            hit_rate_top5=("hit_rate@5", "mean"),
            recall_top1=("recall@1", "mean"),
            mrr_top10=("rr@10", "mean"),
        )
        .reset_index()
    )

    return resumo


# ============================================================
# ANÁLISE 5 — DOCUMENTOS INCORRETOS RECORRENTES
# ============================================================

def analisar_documentos_incorretos(
    rankings,
    faq,
):

    perguntas_por_id = dict(zip(
        faq["id_faq"],
        faq["pergunta"],
    ))

    registros = []

    for _, linha in rankings.iterrows():

        ranking = json.loads(
            linha["ranking_ids"]
        )

        relevantes = set(json.loads(
            linha["ids_relevantes"]
        ))

        scores = json.loads(
            linha["ranking_scores"]
        )

        if not ranking:
            continue

        primeiro = ranking[0]

        if primeiro in relevantes:
            continue

        posicao = posicao_relevante(
            ranking,
            relevantes,
        )

        registros.append({
            "abordagem": linha["abordagem"],
            "id_teste": int(linha["id_teste"]),
            "id_faq_original": int(
                linha["id_faq_original"]
            ),

            "consulta": linha["consulta"],

            "id_top1_incorreto": primeiro,

            "pergunta_top1_incorreta": (
                perguntas_por_id[primeiro]
            ),

            "score_top1": scores[0],

            "posicao_primeiro_relevante": (
                posicao
            ),

            "score_primeiro_relevante": (
                scores[posicao - 1]
                if posicao is not None
                else np.nan
            ),

            "relevante_ausente_top10": int(
                posicao is None
            ),
        })

    erros = pd.DataFrame(registros)

    if erros.empty:
        return erros, pd.DataFrame()

    frequencias = (
        erros.groupby([
            "abordagem",
            "id_top1_incorreto",
            "pergunta_top1_incorreta",
        ])
        .size()
        .reset_index(name="frequencia")
        .sort_values(
            ["abordagem", "frequencia"],
            ascending=[True, False],
        )
    )

    return erros, frequencias


# ============================================================
# ANÁLISE 6 — EFEITO DA PONDERAÇÃO IDF
# ============================================================

def analisar_efeito_idf(
    tabela_acertos,
    caracteristicas,
):

    dados = tabela_acertos.reset_index().merge(
        caracteristicas,
        on="id_teste",
        validate="one_to_one",
    )

    mean = dados["Word2Vec Mean"]
    weighted = dados["Word2Vec IDF"]

    dados["grupo"] = np.select(
        [
            (mean == 1) & (weighted == 1),
            (mean == 1) & (weighted == 0),
            (mean == 0) & (weighted == 1),
            (mean == 0) & (weighted == 0),
        ],
        [
            "ambos_acertam",
            "apenas_mean_acerta",
            "apenas_idf_acerta",
            "ambos_erram",
        ],
        default="indefinido",
    )

    resumo = (
        dados.groupby("grupo")
        .agg(
            n_consultas=("id_teste", "size"),

            jaccard_medio=("jaccard", "mean"),

            n_tokens_introduzidos_medio=(
                "n_tokens_introduzidos",
                "mean",
            ),

            n_tokens_sem_idf_medio=(
                "n_tokens_introduzidos_sem_idf",
                "mean",
            ),

            idf_medio_introduzidos=(
                "idf_medio_introduzidos",
                "mean",
            ),

            proporcao_media_pesos_introduzidos=(
                "proporcao_pesos_introduzidos",
                "mean",
            ),

            taxa_oov_original_media=(
                "taxa_oov_original",
                "mean",
            ),
        )
        .reset_index()
    )

    return dados, resumo


# ============================================================
# ANÁLISE 7 — TESTE EXATO DE MCNEMAR
# ============================================================

def teste_mcnemar(tabela_acertos):

    resultados = []

    pares = list(combinations(METODOS, 2))

    for metodo_a, metodo_b in pares:

        a = tabela_acertos[metodo_a]
        b = tabela_acertos[metodo_b]

        n10 = int(
            ((a == 1) & (b == 0)).sum()
        )

        n01 = int(
            ((a == 0) & (b == 1)).sum()
        )

        discordantes = n10 + n01

        if discordantes == 0:

            p_valor = 1.0

        else:

            p_valor = binomtest(
                k=n10,
                n=discordantes,
                p=0.5,
                alternative="two-sided",
            ).pvalue

        # Correção de Bonferroni:
        # três comparações pareadas.
        p_ajustado = min(
            p_valor * len(pares),
            1.0,
        )

        resultados.append({
            "metodo_a": metodo_a,
            "metodo_b": metodo_b,
            "apenas_a_acerta": n10,
            "apenas_b_acerta": n01,
            "n_discordantes": discordantes,
            "p_valor": p_valor,
            "p_valor_bonferroni": p_ajustado,
            "significativo_005": (
                p_ajustado < 0.05
            ),
        })

    return pd.DataFrame(resultados)


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    print("Carregando arquivos...")

    faq = pd.read_csv(
        DATA_DIR / "faq_base.csv"
    )

    teste = pd.read_csv(
        DATA_DIR / "faq_teste.csv"
    )

    rankings = pd.read_csv(
        RESULTS_DIR / "rankings_detalhados.csv"
    )

    assert len(faq) == 898
    assert len(teste) == 898

    assert len(rankings) == (
        len(teste) * len(METODOS)
    )

    assert faq["id_faq"].is_unique
    assert teste["id_teste"].is_unique

    assert not rankings.duplicated(
        ["abordagem", "id_teste"]
    ).any()

    assert set(rankings["abordagem"]) == set(
        METODOS
    )

    for metodo in METODOS:

        ids_metodo = set(
            rankings.loc[
                rankings["abordagem"] == metodo,
                "id_teste",
            ]
        )

        assert ids_metodo == set(teste["id_teste"])

    print("Carregando Word2Vec...")

    embeddings = load_word2vec(MODEL_DIR)

    preprocessador = criar_preprocessador()

    # --------------------------------------------------------
    # Comparação pareada
    # --------------------------------------------------------

    print("\n=== COMPARAÇÃO PAREADA ===")

    tabela, intersecoes, comparacoes = (
        analisar_acertos_pareados(rankings)
    )

    print(intersecoes.to_string(index=False))
    print(comparacoes.to_string(index=False))

    salvar_csv(
        intersecoes,
        "intersecoes_acertos.csv",
    )

    salvar_csv(
        comparacoes,
        "comparacoes_pareadas.csv",
    )

    # --------------------------------------------------------
    # Características das consultas
    # --------------------------------------------------------

    print("\n=== CARACTERÍSTICAS DAS CONSULTAS ===")

    caracteristicas, pesos_idf = (
        analisar_consultas(
            faq,
            teste,
            embeddings,
            preprocessador,
        )
    )

    print(
        caracteristicas["jaccard"]
        .describe()
        .to_string()
    )

    salvar_csv(
        caracteristicas,
        "caracteristicas_consultas.csv",
    )

    salvar_csv(
        pesos_idf,
        "pesos_idf.csv",
    )

    # --------------------------------------------------------
    # Acertos e falhas
    # --------------------------------------------------------

    print("\n=== CARACTERÍSTICAS DOS ACERTOS E FALHAS ===")

    dados, resumo = analisar_caracteristicas(
        rankings,
        caracteristicas,
    )

    print(resumo.round(6).to_string(index=False))

    salvar_csv(
        resumo,
        "resumo_acertos_falhas.csv",
    )

    salvar_csv(
        dados,
        "analise_completa_consultas.csv",
    )

    # --------------------------------------------------------
    # Sobreposição lexical
    # --------------------------------------------------------

    print("\n=== DESEMPENHO POR FAIXA DE JACCARD ===")

    faixas = analisar_faixas_jaccard(dados)

    print(faixas.round(6).to_string(index=False))

    salvar_csv(
        faixas,
        "desempenho_por_jaccard.csv",
    )

    # --------------------------------------------------------
    # Documentos incorretos
    # --------------------------------------------------------

    print("\n=== DOCUMENTOS INCORRETOS RECORRENTES ===")

    erros, frequencias = (
        analisar_documentos_incorretos(
            rankings,
            faq,
        )
    )

    if not frequencias.empty:

        print(
            frequencias.groupby("abordagem")
            .head(5)
            .to_string(index=False)
        )

    salvar_csv(
        erros,
        "erros_top1_detalhados.csv",
    )

    salvar_csv(
        frequencias,
        "frequencia_documentos_incorretos.csv",
    )

    # --------------------------------------------------------
    # Efeito da ponderação IDF
    # --------------------------------------------------------

    print("\n=== EFEITO DA PONDERAÇÃO IDF ===")

    efeito_idf, resumo_idf = analisar_efeito_idf(
        tabela,
        caracteristicas,
    )

    print(
        resumo_idf.round(6)
        .to_string(index=False)
    )

    salvar_csv(
        efeito_idf,
        "efeito_idf_consultas.csv",
    )

    salvar_csv(
        resumo_idf,
        "efeito_idf_resumo.csv",
    )

    # --------------------------------------------------------
    # Significância estatística
    # --------------------------------------------------------

    print("\n=== TESTE EXATO DE MCNEMAR ===")

    # Exclui apenas a segunda ocorrência de consultas
    # textualmente idênticas da análise inferencial.
    # O benchmark original permanece inalterado.

    ids_unicos = teste.drop_duplicates(
        subset="pergunta_alternativa",
        keep="first",
    )["id_teste"]

    tabela_inferencial = tabela.loc[
        tabela.index.isin(ids_unicos)
    ]

    print(
        "Consultas utilizadas no teste:",
        len(tabela_inferencial),
    )

    significancia = teste_mcnemar(
        tabela_inferencial
    )

    significancia["n_consultas"] = len(
        tabela_inferencial
    )

    print(
        significancia.to_string(index=False)
    )

    salvar_csv(
        significancia,
        "teste_mcnemar.csv",
    )

    print("\n" + "=" * 65)
    print("ANÁLISE DIAGNÓSTICA CONCLUÍDA")
    print("=" * 65)

    print(f"Resultados salvos em:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
