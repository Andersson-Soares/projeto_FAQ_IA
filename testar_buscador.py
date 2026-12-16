
from pathlib import Path

import pandas as pd

from faqia.word2vec_loader import load_word2vec
from faqia.preprocessamento import PreprocessadorTexto
from faqia.word2vec import BuscadorWord2Vec


RAIZ = Path(__file__).resolve().parent

MODEL_DIR = RAIZ / "models" / "word2vec"
DATA_DIR = RAIZ / "data" / "processed"


print("Carregando modelo...")

embeddings = load_word2vec(MODEL_DIR)

faq = pd.read_csv(DATA_DIR / "faq_base.csv")
teste = pd.read_csv(DATA_DIR / "faq_teste.csv")

pp = PreprocessadorTexto(
    backend="nltk",
    remover_acentos=False,
    lematizar=False,
    manter_stopwords=(
        "não", "nem", "sem",
        "como", "quando", "onde",
        "qual", "quais", "quem",
        "quanto", "quantos",
        "quanta", "quantas",
    ),
)

perguntas = faq["pergunta"].tolist()
ids = faq["id_faq"].tolist()

perguntas_por_id = dict(zip(ids, perguntas))

for metodo in ("mean", "weighted"):

    print("\n" + "=" * 60)
    print(f"MÉTODO: {metodo}")
    print("=" * 60)

    buscador = BuscadorWord2Vec(
        embeddings=embeddings,
        preprocessador=pp,
        metodo=metodo,
    )

    buscador.fit(perguntas, ids)

    print(f"Documentos: {buscador.n_documentos}")
    print(
        f"Documentos válidos: "
        f"{buscador.n_documentos_validos}"
    )
    print(
        f"Documentos nulos: "
        f"{buscador.n_documentos_nulos}"
    )
    print(f"Matriz: {buscador.matriz.shape}")

    print(
        f"Tempo de pré-processamento: "
        f"{buscador.tempo_prep_indice_s:.4f} s"
    )

    print(
        f"Tempo de indexação: "
        f"{buscador.tempo_fit_s:.4f} s"
    )

    for _, linha in teste.head(5).iterrows():

        consulta = linha["pergunta_alternativa"]
        id_correto = linha["id_faq"]

        print(f"\nConsulta: {consulta}")
        print(f"ID correto: {id_correto}")

        ranking = buscador.buscar(consulta, k=5)

        for posicao, (doc_id, score) in enumerate(
            ranking,
            start=1,
        ):
            marcador = (
                "[CORRETO]"
                if doc_id == id_correto
                else ""
            )

            print(
                f"{posicao}. ID={doc_id} | "
                f"Score={score:.6f} | "
                f"{perguntas_por_id[doc_id]} "
                f"{marcador}"
            )

    print("\nTeste de consulta totalmente OOV:")

    print(buscador.buscar("fapdf", k=5))
