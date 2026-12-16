
"""Validação do cenário complementar de recuperação semântica."""

from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import unicodedata

import numpy as np
import pandas as pd

from faqia.preprocessamento import PreprocessadorTexto
from faqia.word2vec_loader import load_word2vec


# ============================================================
# CONFIGURAÇÕES
# ============================================================

RAIZ = Path(__file__).resolve().parent

DATA_DIR = RAIZ / "data" / "processed"

CENARIO_DIR = DATA_DIR / "cenario_semantico"

MODEL_DIR = RAIZ / "models" / "word2vec"

OUTPUT_DIR = (
    RAIZ / "resultados" / "cenario_semantico"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_AMOSTRA = 100

STOPWORDS_PRESERVADAS = (
    "não", "nem", "sem",
    "como", "quando", "onde",
    "qual", "quais", "quem",
    "quanto", "quantos",
    "quanta", "quantas",
)

STATUS_PERMITIDOS = {
    "pendente",
    "aprovada",
    "rejeitada",
}

COLUNAS_IDENTIFICACAO = [
    "id_amostra",
    "id_teste_original",
    "id_faq",
    "pergunta_original",
]

COLUNAS_IMUTAVEIS = [
    *COLUNAS_IDENTIFICACAO,
    "resposta_referencia",
    "titulo",
    "contexto",
    "metodo",
]


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def criar_preprocessador():

    return PreprocessadorTexto(
        backend="nltk",
        remover_acentos=False,
        lematizar=False,
        manter_stopwords=STOPWORDS_PRESERVADAS,
    )


def normalizar_texto(texto):

    texto = unicodedata.normalize(
        "NFKC",
        str(texto),
    )

    return " ".join(
        texto.casefold().split()
    )


def calcular_jaccard(tokens_a, tokens_b):

    a = set(tokens_a)
    b = set(tokens_b)

    uniao = a | b

    if not uniao:
        return np.nan

    return len(a & b) / len(uniao)


def calcular_preservacao(
    tokens_original,
    tokens_alternativa,
):

    original = set(tokens_original)
    alternativa = set(tokens_alternativa)

    if not original:
        return np.nan

    return (
        len(original & alternativa)
        / len(original)
    )


def calcular_sha256(caminho):

    hash_obj = hashlib.sha256()

    with caminho.open("rb") as arquivo:

        for bloco in iter(
            lambda: arquivo.read(65536),
            b"",
        ):

            hash_obj.update(bloco)

    return hash_obj.hexdigest()


def salvar_csv(df, caminho):

    df.to_csv(
        caminho,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Arquivo salvo: {caminho.name}")


# ============================================================
# CARREGAMENTO DOS ARQUIVOS
# ============================================================

def carregar_datasets(arquivo_b):

    caminhos = {

        "faq": DATA_DIR / "faq_base.csv",

        "teste": DATA_DIR / "faq_teste.csv",

        "cenario_a": (
            CENARIO_DIR / "cenario_a_regras.csv"
        ),

        "cenario_b_original": (
            CENARIO_DIR / "cenario_b_semantico.csv"
        ),

        "cenario_b": CENARIO_DIR / arquivo_b,
    }

    datasets = {}

    for nome, caminho in caminhos.items():

        if not caminho.is_file():

            raise FileNotFoundError(
                f"Arquivo não encontrado: {caminho}"
            )

        datasets[nome] = pd.read_csv(
            caminho,
            encoding="utf-8-sig",
            keep_default_na=False,
        )

        print(
            f"{nome}: "
            f"{len(datasets[nome])} registros"
        )

    return datasets, caminhos


# ============================================================
# VALIDAÇÃO ESTRUTURAL
# ============================================================

def validar_estrutura(datasets):

    faq = datasets["faq"]

    teste = datasets["teste"]

    a = datasets["cenario_a"]

    b_original = datasets["cenario_b_original"]

    b = datasets["cenario_b"]

    if len(faq) != 898:

        raise ValueError(
            "A base canônica deve possuir 898 FAQs."
        )

    if len(teste) != 898:

        raise ValueError(
            "O conjunto original deve possuir "
            "898 consultas."
        )

    for nome, df in (
        ("Cenário A", a),
        ("Cenário B original", b_original),
        ("Cenário B", b),
    ):

        if len(df) != N_AMOSTRA:

            raise ValueError(
                f"{nome}: quantidade incorreta "
                "de registros."
            )

        for coluna in COLUNAS_IDENTIFICACAO:

            if coluna not in df.columns:

                raise ValueError(
                    f"{nome}: coluna ausente: "
                    f"{coluna}"
                )

        for coluna in (
            "id_amostra",
            "id_faq",
            "id_teste_original",
        ):

            if not df[coluna].is_unique:

                raise ValueError(
                    f"{nome}: IDs duplicados "
                    f"em {coluna}."
                )

        if set(df["id_amostra"]) != set(
            range(1, N_AMOSTRA + 1)
        ):

            raise ValueError(
                f"{nome}: IDs da amostra inválidos."
            )

    if set(b.columns) != set(b_original.columns):

        raise ValueError(
            "As colunas do cenário B foram alteradas."
        )

    a = a.sort_values(
        "id_amostra"
    ).reset_index(drop=True)

    b = b.sort_values(
        "id_amostra"
    ).reset_index(drop=True)

    b_original = b_original.sort_values(
        "id_amostra"
    ).reset_index(drop=True)

    # Confere o pareamento entre os cenários.
    for coluna in COLUNAS_IDENTIFICACAO:

        if not a[coluna].equals(b[coluna]):

            raise ValueError(
                "Inconsistência entre A e B "
                f"na coluna {coluna}."
            )

    # Impede alterações nas informações de referência.
    for coluna in COLUNAS_IMUTAVEIS:

        if not b[coluna].equals(
            b_original[coluna]
        ):

            raise ValueError(
                "Informação original alterada "
                f"na coluna {coluna}."
            )

    if not faq["id_faq"].is_unique:

        raise ValueError(
            "IDs duplicados na base canônica."
        )

    if not teste["id_teste"].is_unique:

        raise ValueError(
            "IDs duplicados no teste original."
        )

    faq_por_id = faq.set_index("id_faq")

    teste_por_id = teste.set_index("id_teste")

    # Confere os registros contra os datasets originais.
    for _, linha in a.iterrows():

        id_faq = linha["id_faq"]

        id_teste = linha["id_teste_original"]

        if id_faq not in faq_por_id.index:

            raise ValueError(
                f"FAQ inexistente: {id_faq}"
            )

        if id_teste not in teste_por_id.index:

            raise ValueError(
                f"Consulta inexistente: {id_teste}"
            )

        original = faq_por_id.loc[id_faq]

        consulta = teste_por_id.loc[id_teste]

        if linha["pergunta_original"] != original[
            "pergunta"
        ]:

            raise ValueError(
                f"Pergunta canônica alterada: {id_faq}"
            )

        if consulta["id_faq"] != id_faq:

            raise ValueError(
                f"Pareamento incorreto: {id_teste}"
            )

        if linha["pergunta_alternativa"] != consulta[
            "pergunta_alternativa"
        ]:

            raise ValueError(
                f"Consulta do cenário A alterada: "
                f"{id_teste}"
            )

    if not a["metodo"].eq("regras").all():

        raise ValueError(
            "Método incorreto no cenário A."
        )

    if not b["metodo"].eq("semantica").all():

        raise ValueError(
            "Método incorreto no cenário B."
        )

    status = (
        b["status_validacao"]
        .str.strip()
        .str.casefold()
    )

    if not status.isin(STATUS_PERMITIDOS).all():

        raise ValueError(
            "Existem status de validação inválidos."
        )

    b["status_validacao"] = status

    print("\nValidação estrutural concluída.")

    return a, b


# ============================================================
# VALIDAÇÃO AUTOMÁTICA DAS PARÁFRASES
# ============================================================

def validar_parafrases(
    a,
    b,
    faq,
    preprocessador,
):

    registros = []

    alternativas_normalizadas = (
        b["pergunta_alternativa"]
        .map(normalizar_texto)
    )

    duplicadas = alternativas_normalizadas.duplicated(
        keep=False
    )

    canonicas_por_texto = {}

    for _, linha in faq.iterrows():

        chave = normalizar_texto(
            linha["pergunta"]
        )

        canonicas_por_texto.setdefault(
            chave,
            set(),
        ).add(int(linha["id_faq"]))

    for i, linha in b.iterrows():

        original = linha["pergunta_original"]

        alternativa = linha[
            "pergunta_alternativa"
        ]

        alternativa_a = a.loc[
            i,
            "pergunta_alternativa",
        ]

        tokens_original = (
            preprocessador.tokens(original)
        )

        tokens_alternativa = (
            preprocessador.tokens(alternativa)
        )

        problemas = []
        alertas = []

        if not alternativa.strip():

            problemas.append(
                "parafrase_vazia"
            )

        if normalizar_texto(original) == (
            normalizar_texto(alternativa)
        ):

            problemas.append(
                "identica_a_original"
            )

        if normalizar_texto(alternativa_a) == (
            normalizar_texto(alternativa)
        ):

            problemas.append(
                "identica_ao_cenario_a"
            )

        if duplicadas.iloc[i]:

            problemas.append(
                "parafrase_duplicada"
            )

        if not tokens_alternativa:

            problemas.append(
                "sem_tokens_apos_preprocessamento"
            )

        if not linha["origem_parafrase"].strip():

            problemas.append(
                "origem_nao_informada"
            )

        # Detecta correspondência textual com
        # outra pergunta da base de recuperação.
        ids_coincidentes = canonicas_por_texto.get(
            normalizar_texto(alternativa),
            set(),
        )

        id_faq = int(linha["id_faq"])

        relevantes = (
            {622, 874}
            if id_faq in {622, 874}
            else {id_faq}
        )

        outros_ids = (
            ids_coincidentes - relevantes
        )

        if outros_ids:

            alertas.append(
                "coincidencia_com_outra_faq"
            )

        jaccard = calcular_jaccard(
            tokens_original,
            tokens_alternativa,
        )

        preservacao = calcular_preservacao(
            tokens_original,
            tokens_alternativa,
        )

        # Alertas descritivos, não critérios
        # automáticos de rejeição semântica.
        if jaccard == 1.0:

            alertas.append(
                "mesmo_conjunto_de_tokens"
            )

        if preservacao == 1.0:

            alertas.append(
                "todos_termos_originais_preservados"
            )

        if linha["observacoes_validacao"].strip():

            alertas.append(
                "observacao_de_revisao"
            )

        registros.append({

            "id_amostra": int(
                linha["id_amostra"]
            ),

            "id_faq": id_faq,

            "pergunta_original": original,

            "parafrase_regras": alternativa_a,

            "parafrase_semantica": alternativa,

            "jaccard_b": jaccard,

            "preservacao_lexical_b": preservacao,

            "n_problemas": len(problemas),

            "problemas": " | ".join(problemas),

            "n_alertas": len(alertas),

            "alertas": " | ".join(alertas),

            "ids_outras_faqs_coincidentes": (
                json.dumps(sorted(outros_ids))
            ),

            "status_validacao": linha[
                "status_validacao"
            ],

            "observacoes_validacao": linha[
                "observacoes_validacao"
            ],
        })

    return pd.DataFrame(registros)


# ============================================================
# CARACTERÍSTICAS LEXICAIS E COBERTURA OOV
# ============================================================

def calcular_caracteristicas(
    df,
    nome_cenario,
    preprocessador,
    embeddings,
):

    registros = []

    for _, linha in df.iterrows():

        original = linha["pergunta_original"]

        alternativa = linha[
            "pergunta_alternativa"
        ]

        tokens_original = (
            preprocessador.tokens(original)
        )

        tokens_alternativa = (
            preprocessador.tokens(alternativa)
        )

        tokens_oov = [
            token
            for token in tokens_alternativa
            if token not in embeddings
        ]

        n_tokens = len(tokens_alternativa)

        n_oov = len(tokens_oov)

        taxa_oov = (
            n_oov / n_tokens
            if n_tokens > 0
            else np.nan
        )

        registros.append({

            "cenario": nome_cenario,

            "id_amostra": int(
                linha["id_amostra"]
            ),

            "id_faq": int(linha["id_faq"]),

            "pergunta_original": original,

            "pergunta_alternativa": alternativa,

            "jaccard": calcular_jaccard(
                tokens_original,
                tokens_alternativa,
            ),

            "preservacao_lexical": (
                calcular_preservacao(
                    tokens_original,
                    tokens_alternativa,
                )
            ),

            "n_tokens_original": len(
                tokens_original
            ),

            "n_tokens_alternativa": n_tokens,

            "n_tokens_oov": n_oov,

            "taxa_oov": taxa_oov,

            "tokens_oov": json.dumps(
                tokens_oov,
                ensure_ascii=False,
            ),

            "consulta_vazia": int(
                n_tokens == 0
            ),

            "consulta_totalmente_oov": int(
                n_tokens > 0
                and n_tokens == n_oov
            ),
        })

    return pd.DataFrame(registros)


# ============================================================
# COMPARAÇÃO DOS CENÁRIOS
# ============================================================

def comparar_cenarios(
    caracteristicas_a,
    caracteristicas_b,
):

    dados = pd.concat(
        [
            caracteristicas_a,
            caracteristicas_b,
        ],
        ignore_index=True,
    )

    resumo = (
        dados.groupby("cenario")
        .agg(

            n_consultas=(
                "id_amostra", "size"
            ),

            jaccard_medio=(
                "jaccard", "mean"
            ),

            jaccard_mediano=(
                "jaccard", "median"
            ),

            jaccard_std=(
                "jaccard", "std"
            ),

            jaccard_min=(
                "jaccard", "min"
            ),

            jaccard_max=(
                "jaccard", "max"
            ),

            preservacao_lexical_media=(
                "preservacao_lexical", "mean"
            ),

            preservacao_lexical_mediana=(
                "preservacao_lexical", "median"
            ),

            n_tokens_medio=(
                "n_tokens_alternativa", "mean"
            ),

            total_tokens=(
                "n_tokens_alternativa", "sum"
            ),

            total_oov=(
                "n_tokens_oov", "sum"
            ),

            taxa_oov_media_consulta=(
                "taxa_oov", "mean"
            ),

            consultas_vazias=(
                "consulta_vazia", "sum"
            ),

            consultas_totalmente_oov=(
                "consulta_totalmente_oov", "sum"
            ),
        )
        .reset_index()
    )

    resumo["cobertura_tokens_pct"] = (
        1
        - resumo["total_oov"]
        / resumo["total_tokens"].replace(0, np.nan)
    ) * 100

    pareado = caracteristicas_a[[
        "id_amostra",
        "id_faq",
        "jaccard",
        "preservacao_lexical",
        "taxa_oov",
    ]].merge(

        caracteristicas_b[[
            "id_amostra",
            "id_faq",
            "jaccard",
            "preservacao_lexical",
            "taxa_oov",
        ]],

        on=[
            "id_amostra",
            "id_faq",
        ],

        suffixes=("_a", "_b"),

        validate="one_to_one",
    )

    for metrica in (
        "jaccard",
        "preservacao_lexical",
        "taxa_oov",
    ):

        pareado[f"delta_{metrica}"] = (
            pareado[f"{metrica}_b"]
            - pareado[f"{metrica}_a"]
        )

    return dados, resumo, pareado


# ============================================================
# EXPORTAÇÃO DO ARQUIVO PARA REVISÃO HUMANA
# ============================================================

def preparar_revisao(b):

    caminho = (
        CENARIO_DIR
        / "cenario_b_semantico_revisao.csv"
    )

    # Nunca sobrescreve uma revisão já iniciada.
    if caminho.exists():

        print(
            "Arquivo de revisão já existente. "
            "Conteúdo preservado."
        )

        return

    salvar_csv(b, caminho)


# ============================================================
# FINALIZAÇÃO DO CENÁRIO B
# ============================================================

def finalizar_cenario(
    b,
    relatorio,
    caracteristicas_b,
    caminhos,
    resumo,
):

    problemas = relatorio[
        relatorio["n_problemas"] > 0
    ]

    if not problemas.empty:

        raise ValueError(
            f"Existem {len(problemas)} registros "
            "com problemas automáticos."
        )

    nao_aprovadas = b[
        b["status_validacao"] != "aprovada"
    ]

    if not nao_aprovadas.empty:

        raise ValueError(
            f"Existem {len(nao_aprovadas)} "
            "paráfrases sem aprovação humana."
        )

    final = b.merge(

        caracteristicas_b[[
            "id_amostra",
            "id_faq",
            "jaccard",
            "preservacao_lexical",
            "n_tokens_alternativa",
            "n_tokens_oov",
            "taxa_oov",
        ]],

        on=[
            "id_amostra",
            "id_faq",
        ],

        validate="one_to_one",
    )

    caminho_final = (
        CENARIO_DIR
        / "cenario_b_semantico_validado.csv"
    )

    caminho_metadados = (
        CENARIO_DIR
        / "metadados_validacao_semantica.json"
    )

    if (
        caminho_final.exists()
        or caminho_metadados.exists()
    ):

        raise FileExistsError(
            "Já existem arquivos da validação final. "
            "Faça um backup antes de substituí-los."
        )

    salvar_csv(
        final,
        caminho_final,
    )

    metadados = {

        "data_validacao_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "n_consultas": len(final),

        "n_aprovadas": int(
            final["status_validacao"]
            .eq("aprovada")
            .sum()
        ),

        "n_problemas_automaticos": int(
            relatorio["n_problemas"].sum()
        ),

        "origens_parafrases": (
            final["origem_parafrase"]
            .value_counts()
            .to_dict()
        ),

        "arquivos_origem": {

            nome: {
                "arquivo": caminho.name,
                "sha256": calcular_sha256(caminho),
            }

            for nome, caminho in caminhos.items()
        },

        "arquivo_validado": {

            "arquivo": caminho_final.name,

            "sha256": calcular_sha256(
                caminho_final
            ),
        },

        "preprocessamento": {

            "backend": "nltk",

            "remover_acentos": False,

            "lematizar": False,

            "stopwords_preservadas": list(
                STOPWORDS_PRESERVADAS
            ),
        },

        "estatisticas_cenarios": json.loads(
            resumo.to_json(
                orient="records"
            )
        ),

        "observacao": (
            "A aprovação humana foi registrada "
            "no arquivo de revisão. As verificações "
            "automáticas não garantem equivalência "
            "semântica."
        ),
    }

    with caminho_metadados.open(
        "w",
        encoding="utf-8",
    ) as arquivo:

        json.dump(
            metadados,
            arquivo,
            ensure_ascii=False,
            indent=4,
        )

    print(
        "Arquivo salvo:",
        caminho_metadados.name,
    )

    print("\nCENÁRIO B FINALIZADO COM SUCESSO")


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validação do cenário semântico."
        )
    )

    parser.add_argument(

        "--finalizar",

        action="store_true",

        help=(
            "Exporta o conjunto definitivo "
            "após aprovação humana."
        ),
    )

    parser.add_argument(

        "--arquivo-b",

        default=None,

        help=(
            "Nome do CSV do cenário B "
            "a ser analisado."
        ),
    )

    args = parser.parse_args()

    if args.arquivo_b:

        arquivo_b = args.arquivo_b

    elif args.finalizar:

        arquivo_b = (
            "cenario_b_semantico_revisao.csv"
        )

    else:

        arquivo_b = (
            "cenario_b_semantico_proposto.csv"
        )

    print("=" * 65)
    print("VALIDAÇÃO DO CENÁRIO SEMÂNTICO")
    print("=" * 65)

    print("\nCarregando datasets...")

    datasets, caminhos = carregar_datasets(
        arquivo_b
    )

    print("\nValidando estrutura...")

    a, b = validar_estrutura(datasets)

    preprocessador = criar_preprocessador()

    print("\nValidando paráfrases...")

    relatorio = validar_parafrases(
        a,
        b,
        datasets["faq"],
        preprocessador,
    )

    print("\nCarregando Word2Vec...")

    embeddings = load_word2vec(MODEL_DIR)

    print("\nCalculando características lexicais...")

    caracteristicas_a = calcular_caracteristicas(
        a,
        "A_regras",
        preprocessador,
        embeddings,
    )

    caracteristicas_b = calcular_caracteristicas(
        b,
        "B_semantico",
        preprocessador,
        embeddings,
    )

    dados, resumo, pareado = comparar_cenarios(
        caracteristicas_a,
        caracteristicas_b,
    )

    # --------------------------------------------------------
    # Resultados da validação
    # --------------------------------------------------------

    print("\n=== VALIDAÇÃO AUTOMÁTICA ===")

    print(
        "Registros com problemas:",
        int(
            (relatorio["n_problemas"] > 0).sum()
        ),
    )

    print(
        "Registros com alertas:",
        int(
            (relatorio["n_alertas"] > 0).sum()
        ),
    )

    problemas = relatorio[
        relatorio["n_problemas"] > 0
    ]

    if not problemas.empty:

        print(
            problemas[[
                "id_amostra",
                "id_faq",
                "problemas",
            ]].to_string(index=False)
        )

    print("\n=== STATUS DA VALIDAÇÃO HUMANA ===")

    print(
        b["status_validacao"]
        .value_counts()
        .to_string()
    )

    print("\n=== COMPARAÇÃO ENTRE CENÁRIOS ===")

    print(
        resumo.round(6)
        .to_string(index=False)
    )

    print("\n=== DIFERENÇAS PAREADAS ===")

    print(
        pareado[[
            "delta_jaccard",
            "delta_preservacao_lexical",
            "delta_taxa_oov",
        ]]
        .describe()
        .round(6)
        .to_string()
    )

    print(
        "\nConsultas com redução de Jaccard:",
        int(
            (pareado["delta_jaccard"] < 0).sum()
        ),
    )

    print(
        "Consultas com redução da preservação lexical:",
        int(
            (
                pareado["delta_preservacao_lexical"]
                < 0
            ).sum()
        ),
    )

    # --------------------------------------------------------
    # Salvamento dos relatórios
    # --------------------------------------------------------

    salvar_csv(
        relatorio,
        OUTPUT_DIR / "relatorio_validacao.csv",
    )

    salvar_csv(
        dados,
        OUTPUT_DIR / "caracteristicas_cenarios.csv",
    )

    salvar_csv(
        resumo,
        OUTPUT_DIR / "comparacao_lexical_cenarios.csv",
    )

    salvar_csv(
        pareado,
        OUTPUT_DIR / "comparacao_lexical_pareada.csv",
    )

    # --------------------------------------------------------
    # Revisão ou finalização
    # --------------------------------------------------------

    if args.finalizar:

        finalizar_cenario(
            b,
            relatorio,
            caracteristicas_b,
            caminhos,
            resumo,
        )

    else:

        preparar_revisao(b)

        print("\nDIAGNÓSTICO CONCLUÍDO")

        print(
            "Realize a revisão humana antes "
            "de executar --finalizar."
        )

    print("\n" + "=" * 65)

    print(f"Relatórios salvos em:\n{OUTPUT_DIR}")

    print("=" * 65)


if __name__ == "__main__":
    main()
