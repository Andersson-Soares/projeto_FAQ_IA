
"""Preparação do cenário complementar de recuperação semântica."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd

from faqia.preprocessamento import PreprocessadorTexto


# ============================================================
# CONFIGURAÇÕES
# ============================================================

RAIZ = Path(__file__).resolve().parent

DATA_DIR = RAIZ / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "cenario_semantico"

N_AMOSTRA = 100
SEED = 42

STOPWORDS_PRESERVADAS = (
    "não", "nem", "sem",
    "como", "quando", "onde",
    "qual", "quais", "quem",
    "quanto", "quantos",
    "quanta", "quantas",
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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


def calcular_jaccard(tokens_a, tokens_b):

    a = set(tokens_a)
    b = set(tokens_b)

    uniao = a | b

    if not uniao:
        return np.nan

    return len(a & b) / len(uniao)


def calcular_preservacao_lexical(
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


def salvar_csv(df, nome):

    caminho = OUTPUT_DIR / nome

    df.to_csv(
        caminho,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Arquivo salvo: {nome}")


# ============================================================
# VALIDAÇÃO DOS DATASETS
# ============================================================

def validar_datasets(faq, teste):

    colunas_faq = {
        "id_faq",
        "pergunta",
        "resposta",
        "titulo",
        "contexto",
        "split_original",
    }

    colunas_teste = {
        "id_teste",
        "id_faq",
        "pergunta_original",
        "pergunta_alternativa",
        "metodo",
    }

    faltantes_faq = (
        colunas_faq - set(faq.columns)
    )

    faltantes_teste = (
        colunas_teste - set(teste.columns)
    )

    if faltantes_faq:

        raise ValueError(
            f"Colunas ausentes na FAQ: "
            f"{faltantes_faq}"
        )

    if faltantes_teste:

        raise ValueError(
            f"Colunas ausentes no teste: "
            f"{faltantes_teste}"
        )

    if not faq["id_faq"].is_unique:

        raise ValueError(
            "IDs duplicados na base canônica."
        )

    if not teste["id_teste"].is_unique:

        raise ValueError(
            "IDs duplicados no conjunto de teste."
        )

    if not teste["id_faq"].is_unique:

        raise ValueError(
            "Esperava-se uma consulta por FAQ "
            "no cenário original."
        )

    if set(faq["id_faq"]) != set(teste["id_faq"]):

        raise ValueError(
            "As perguntas canônicas e as consultas "
            "não possuem correspondência completa."
        )

    if faq["pergunta"].isna().any():

        raise ValueError(
            "Existem perguntas canônicas ausentes."
        )

    if teste["pergunta_alternativa"].isna().any():

        raise ValueError(
            "Existem consultas alternativas ausentes."
        )

    if faq["pergunta"].str.strip().eq("").any():

        raise ValueError(
            "Existem perguntas canônicas vazias."
        )

    if teste["pergunta_alternativa"].str.strip().eq("").any():

        raise ValueError(
            "Existem consultas alternativas vazias."
        )

    if not teste["metodo"].eq("regras").all():

        raise ValueError(
            "O cenário A deve conter apenas "
            "paráfrases geradas por regras."
        )

    print("Validação dos datasets concluída.")


# ============================================================
# CONSTRUÇÃO DA BASE DE AMOSTRAGEM
# ============================================================

def construir_base_amostragem(faq, teste):

    base = faq.merge(
        teste,
        on="id_faq",
        how="inner",
        validate="one_to_one",
    )

    if not base["pergunta"].eq(
        base["pergunta_original"]
    ).all():

        raise ValueError(
            "Inconsistência entre perguntas "
            "canônicas e perguntas originais."
        )

    # Mantém a ordem determinística dos IDs.
    base = base.sort_values(
        "id_faq"
    ).reset_index(drop=True)

    # Evita selecionar duas vezes a mesma
    # intenção conhecida, diferenciada apenas
    # por capitalização.
    base["chave_canonica"] = (
        base["pergunta"]
        .str.strip()
        .str.casefold()
    )

    n_antes = len(base)

    base = base.drop_duplicates(
        subset="chave_canonica",
        keep="first",
    ).copy()

    n_removidos = n_antes - len(base)

    print(
        "Perguntas elegíveis para amostragem:",
        len(base),
    )

    print(
        "Duplicatas removidas da amostragem:",
        n_removidos,
    )

    return base, n_removidos


# ============================================================
# SELEÇÃO ALEATÓRIA
# ============================================================

def selecionar_amostra(base):

    if N_AMOSTRA > len(base):

        raise ValueError(
            "A amostra solicitada é maior "
            "do que a população elegível."
        )

    amostra = base.sample(
        n=N_AMOSTRA,
        replace=False,
        random_state=SEED,
    ).copy()

    amostra = amostra.sort_values(
        "id_faq"
    ).reset_index(drop=True)

    amostra.insert(
        0,
        "id_amostra",
        range(1, len(amostra) + 1),
    )

    return amostra


# ============================================================
# CONSTRUÇÃO DO CENÁRIO A
# ============================================================

def construir_cenario_a(
    amostra,
    preprocessador,
):

    registros = []

    for _, linha in amostra.iterrows():

        original = linha["pergunta"]

        alternativa = linha[
            "pergunta_alternativa"
        ]

        tokens_original = (
            preprocessador.tokens(original)
        )

        tokens_alternativa = (
            preprocessador.tokens(alternativa)
        )

        registros.append({

            "id_amostra": int(
                linha["id_amostra"]
            ),

            "id_teste_original": int(
                linha["id_teste"]
            ),

            "id_faq": int(
                linha["id_faq"]
            ),

            "pergunta_original": original,

            "pergunta_alternativa": alternativa,

            "metodo": "regras",

            "jaccard": calcular_jaccard(
                tokens_original,
                tokens_alternativa,
            ),

            "preservacao_lexical": (
                calcular_preservacao_lexical(
                    tokens_original,
                    tokens_alternativa,
                )
            ),

            "n_tokens_original": len(
                tokens_original
            ),

            "n_tokens_alternativa": len(
                tokens_alternativa
            ),
        })

    return pd.DataFrame(registros)


# ============================================================
# PREPARAÇÃO DO CENÁRIO B
# ============================================================

def preparar_cenario_b(amostra):

    registros = []

    for _, linha in amostra.iterrows():

        registros.append({

            "id_amostra": int(
                linha["id_amostra"]
            ),

            "id_teste_original": int(
                linha["id_teste"]
            ),

            "id_faq": int(
                linha["id_faq"]
            ),

            "pergunta_original": linha[
                "pergunta"
            ],

            "resposta_referencia": linha[
                "resposta"
            ],

            "titulo": linha["titulo"],

            "contexto": linha["contexto"],

            "pergunta_alternativa": "",

            "metodo": "semantica",

            "origem_parafrase": "",

            "status_validacao": "pendente",

            "observacoes_validacao": "",
        })

    return pd.DataFrame(registros)


# ============================================================
# METADADOS EXPERIMENTAIS
# ============================================================

def salvar_metadados(
    faq_path,
    teste_path,
    faq,
    teste,
    base,
    amostra,
    cenario_a,
    n_removidos,
):

    metadados = {

        "experimento": (
            "Comparação pareada entre paráfrases "
            "por regras e paráfrases semânticas"
        ),

        "data_preparacao_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "seed": SEED,

        "n_faq_indice": len(faq),

        "n_consultas_originais": len(teste),

        "n_perguntas_elegiveis": len(base),

        "n_duplicatas_removidas_amostragem": (
            n_removidos
        ),

        "n_amostra": len(amostra),

        "amostragem": (
            "Aleatória simples sem reposição"
        ),

        "criterio_deduplicacao": (
            "Pergunta canônica após strip "
            "e casefold, mantendo o menor ID"
        ),

        "selecao_independente_dos_resultados": True,

        "base_recuperacao_alterada": False,

        "ids_faq_selecionados": (
            amostra["id_faq"]
            .astype(int)
            .tolist()
        ),

        "preprocessamento": {

            "backend": "nltk",

            "remover_acentos": False,

            "lematizar": False,

            "stopwords_preservadas": list(
                STOPWORDS_PRESERVADAS
            ),
        },

        "cenario_a": {

            "metodo": "regras",

            "n_consultas": len(cenario_a),

            "jaccard_medio": float(
                cenario_a["jaccard"].mean()
            ),

            "preservacao_lexical_media": float(
                cenario_a[
                    "preservacao_lexical"
                ].mean()
            ),
        },

        "cenario_b": {

            "metodo": "semantica",

            "n_consultas_planejadas": len(amostra),

            "status": "aguardando_geracao_validacao",
        },

        "versoes": {

            "numpy": np.__version__,

            "pandas": pd.__version__,
        },

        "arquivos_origem": {

            "faq_base": {

                "arquivo": faq_path.name,

                "sha256": calcular_sha256(
                    faq_path
                ),
            },

            "faq_teste": {

                "arquivo": teste_path.name,

                "sha256": calcular_sha256(
                    teste_path
                ),
            },
        },
    }

    caminho = (
        OUTPUT_DIR
        / "metadados_cenario_semantico.json"
    )

    with caminho.open(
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
        "Arquivo salvo: "
        "metadados_cenario_semantico.json"
    )


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    print("=" * 65)
    print("PREPARAÇÃO DO CENÁRIO SEMÂNTICO")
    print("=" * 65)

    arquivos_saida = (
        "amostra_selecionada.csv",
        "cenario_a_regras.csv",
        "cenario_b_semantico.csv",
        "metadados_cenario_semantico.json",
    )

    existentes = [
        nome
        for nome in arquivos_saida
        if (OUTPUT_DIR / nome).exists()
    ]

    if existentes:

        raise FileExistsError(
            "Já existem arquivos do cenário "
            f"complementar: {existentes}. "
            "Faça um backup antes de repetir "
            "a preparação."
        )

    faq_path = DATA_DIR / "faq_base.csv"

    teste_path = DATA_DIR / "faq_teste.csv"

    print("\nCarregando datasets...")

    faq = pd.read_csv(faq_path)

    teste = pd.read_csv(teste_path)

    print(f"Perguntas canônicas: {len(faq)}")

    print(f"Consultas originais: {len(teste)}")

    validar_datasets(faq, teste)

    print("\nConstruindo base de amostragem...")

    base, n_removidos = (
        construir_base_amostragem(faq, teste)
    )

    print("\nSelecionando amostra...")

    amostra = selecionar_amostra(base)

    print(f"Seed: {SEED}")

    print(f"Perguntas selecionadas: {len(amostra)}")

    print("\nInicializando pré-processador...")

    preprocessador = criar_preprocessador()

    print("\nConstruindo cenário A...")

    cenario_a = construir_cenario_a(
        amostra,
        preprocessador,
    )

    print("\nPreparando cenário B...")

    cenario_b = preparar_cenario_b(amostra)

    # --------------------------------------------------------
    # Validação do pareamento
    # --------------------------------------------------------

    if not cenario_a["id_faq"].equals(
        cenario_b["id_faq"]
    ):

        raise ValueError(
            "Os cenários não estão pareados."
        )

    if len(cenario_a) != N_AMOSTRA:

        raise ValueError(
            "Tamanho incorreto do cenário A."
        )

    if len(cenario_b) != N_AMOSTRA:

        raise ValueError(
            "Tamanho incorreto do cenário B."
        )

    # --------------------------------------------------------
    # Estatísticas descritivas
    # --------------------------------------------------------

    print("\n=== DISTRIBUIÇÃO POR SPLIT ORIGINAL ===")

    print(
        amostra["split_original"]
        .value_counts()
        .to_string()
    )

    print("\n=== DISTRIBUIÇÃO POR TÍTULO ===")

    print(
        amostra["titulo"]
        .value_counts()
        .head(10)
        .to_string()
    )

    print(
        "\nQuantidade de títulos distintos:",
        amostra["titulo"].nunique(),
    )

    print("\n=== JACCARD — CENÁRIO A ===")

    print(
        cenario_a["jaccard"]
        .describe()
        .to_string()
    )

    print("\n=== PRESERVAÇÃO LEXICAL — CENÁRIO A ===")

    print(
        cenario_a["preservacao_lexical"]
        .describe()
        .to_string()
    )

    print("\n=== PRIMEIRAS 10 PERGUNTAS ===")

    print(
        amostra[[
            "id_amostra",
            "id_faq",
            "pergunta",
        ]]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # Salvamento
    # --------------------------------------------------------

    print("\nSalvando arquivos...")

    salvar_csv(
        amostra.drop(columns=["chave_canonica"]),
        "amostra_selecionada.csv",
    )

    salvar_csv(
        cenario_a,
        "cenario_a_regras.csv",
    )

    salvar_csv(
        cenario_b,
        "cenario_b_semantico.csv",
    )

    salvar_metadados(
        faq_path,
        teste_path,
        faq,
        teste,
        base,
        amostra,
        cenario_a,
        n_removidos,
    )

    print("\n" + "=" * 65)
    print("PREPARAÇÃO CONCLUÍDA")
    print("=" * 65)

    print(f"Cenário A: {len(cenario_a)} consultas")

    print(f"Cenário B: {len(cenario_b)} consultas")

    print(
        "Paráfrases semânticas pendentes:",
        cenario_b["status_validacao"]
        .eq("pendente")
        .sum(),
    )

    print(f"\nArquivos salvos em:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
