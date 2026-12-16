
from pathlib import Path
from collections import Counter

import pandas as pd

from faqia.preprocessamento import PreprocessadorTexto
from faqia.word2vec_loader import load_word2vec


RAIZ = Path(__file__).resolve().parent

MODEL_DIR = RAIZ / "models" / "word2vec"
DATA_DIR = RAIZ / "data" / "processed"
RESULTS_DIR = RAIZ / "resultados"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS_PRESERVADAS = (
    "não", "nem", "sem",
    "como", "quando", "onde",
    "qual", "quais", "quem",
    "quanto", "quantos",
    "quanta", "quantas",
)


def analisar_cobertura(textos, preprocessador, embeddings):
    total_tokens = 0
    tokens_encontrados = 0

    vocabulario = set()
    palavras_oov = Counter()

    textos_vazios = 0
    textos_totalmente_oov = 0

    for texto in textos:
        tokens = preprocessador.tokens(texto)

        if not tokens:
            textos_vazios += 1
            continue

        total_tokens += len(tokens)
        vocabulario.update(tokens)

        encontrados = [
            token for token in tokens
            if token in embeddings
        ]

        ausentes = [
            token for token in tokens
            if token not in embeddings
        ]

        tokens_encontrados += len(encontrados)
        palavras_oov.update(ausentes)

        if not encontrados:
            textos_totalmente_oov += 1

    total_oov = total_tokens - tokens_encontrados

    vocabulario_encontrado = sum(
        token in embeddings
        for token in vocabulario
    )

    cobertura = (
        100 * tokens_encontrados / total_tokens
        if total_tokens else 0.0
    )

    cobertura_vocabulario = (
        100 * vocabulario_encontrado / len(vocabulario)
        if vocabulario else 0.0
    )

    return {
        "n_textos": len(textos),
        "total_tokens": total_tokens,
        "tokens_encontrados": tokens_encontrados,
        "tokens_oov": total_oov,
        "cobertura_tokens_pct": cobertura,
        "taxa_oov_pct": (
            100 * total_oov / total_tokens
            if total_tokens else 0.0
        ),
        "vocabulario_unico": len(vocabulario),
        "vocabulario_encontrado": vocabulario_encontrado,
        "cobertura_vocabulario_pct": cobertura_vocabulario,
        "textos_vazios": textos_vazios,
        "textos_totalmente_oov": textos_totalmente_oov,
    }, palavras_oov


def main():
    print("Carregando Word2Vec...")
    embeddings = load_word2vec(MODEL_DIR)

    print("Carregando dataset...")

    faq = pd.read_csv(DATA_DIR / "faq_base.csv")
    teste = pd.read_csv(DATA_DIR / "faq_teste.csv")

    conjuntos = {
        "perguntas_canonicas": faq["pergunta"].tolist(),
        "perguntas_alternativas": (
            teste["pergunta_alternativa"].tolist()
        ),
    }

    configuracoes = {
        "sem_remocao_acentos": False,
        "com_remocao_acentos": True,
    }

    resultados = []
    registros_oov = []

    for nome, remover_acentos in configuracoes.items():

        pp = PreprocessadorTexto(
            backend="nltk",
            remover_acentos=remover_acentos,
            lematizar=False,
            manter_stopwords=STOPWORDS_PRESERVADAS,
        )

        for conjunto, textos in conjuntos.items():

            print(f"\nAnalisando: {nome}")
            print(f"Conjunto: {conjunto}")

            metricas, oov = analisar_cobertura(
                textos,
                pp,
                embeddings,
            )

            resultados.append({
                "configuracao": nome,
                "conjunto": conjunto,
                **metricas,
            })

            for palavra, frequencia in oov.most_common():
                registros_oov.append({
                    "configuracao": nome,
                    "conjunto": conjunto,
                    "palavra": palavra,
                    "frequencia": frequencia,
                })

            print(
                f"Cobertura: "
                f"{metricas['cobertura_tokens_pct']:.2f}%"
            )

            print(
                f"Taxa OOV: "
                f"{metricas['taxa_oov_pct']:.2f}%"
            )

            print(
                f"Textos totalmente OOV: "
                f"{metricas['textos_totalmente_oov']}"
            )

            print("20 tokens OOV mais frequentes:")
            print(oov.most_common(20))

    print("\n=== PERGUNTAS CANÔNICAS TOTALMENTE OOV ===")

    pp = PreprocessadorTexto(
        backend="nltk",
        remover_acentos=False,
        lematizar=False,
        manter_stopwords=STOPWORDS_PRESERVADAS,
    )

    for _, linha in faq.iterrows():
        tokens = pp.tokens(linha["pergunta"])

        if tokens and all(
                token not in embeddings for token in tokens
        ):
            print(f"\nID: {linha['id_faq']}")
            print(f"Pergunta: {linha['pergunta']}")
            print(f"Tokens: {tokens}")

    df = pd.DataFrame(resultados)

    df.to_csv(
        RESULTS_DIR / "cobertura_word2vec.csv",
        index=False,
        encoding="utf-8",
    )

    pd.DataFrame(
        registros_oov,
        columns=[
            "configuracao",
            "conjunto",
            "palavra",
            "frequencia",
        ],
    ).to_csv(
        RESULTS_DIR / "palavras_oov.csv",
        index=False,
        encoding="utf-8",
    )

    print("\n=== RESULTADOS CONSOLIDADOS ===\n")
    print(df.round(4).to_string(index=False))

    print("\nResultados salvos em:")
    print(RESULTS_DIR)


if __name__ == "__main__":
    main()
