"""Executa as etapas 1, 2, 3 e 5 do projeto.

Uso típico (dados reais do FaQuAD em data/raw/):
    python run_pipeline.py --train data/raw/train.csv --dev data/raw/dev.csv

Com paráfrases escritas por pessoas/LLM (recomendado):
    python run_pipeline.py --train ... --dev ... --parafrases-externas data/parafrases.csv

Sem argumentos, usa o mini-dataset de demonstração em data/demo/ (só para testar o código).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from faqia.benchmark import executar_benchmark, para_markdown
from faqia.dados import preparar_dataset
from faqia.preprocessamento import PreprocessadorTexto, backends_disponiveis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", default=None)
    ap.add_argument("--dev", default=None)
    ap.add_argument("--parafrases-externas", default=None)
    ap.add_argument("--n-teste", type=int, default=None, help="limita o nº de perguntas com paráfrase")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeticoes", type=int, default=5)
    ap.add_argument("--saida", default="resultados")
    args = ap.parse_args()

    raiz = Path(__file__).parent
    train, dev, ext = args.train, args.dev, args.parafrases_externas
    demo = False
    if train is None:
        if (raiz / "data/raw/train.csv").exists():
            train, dev = raiz / "data/raw/train.csv", raiz / "data/raw/dev.csv"
        else:
            demo = True
            train, dev = raiz / "data/demo/train.csv", raiz / "data/demo/dev.csv"
            ext = ext or raiz / "data/demo/parafrases_demo.csv"
            print("[aviso] data/raw/train.csv não encontrado -> usando o mini-dataset DEMO "
                  "(números não representam o FaQuAD)\n")
    if dev is not None and not Path(dev).exists():
        dev = None

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    # Etapa 1
    faq, teste = preparar_dataset(train, dev, raiz / "data/processed", args.n_teste, args.seed, ext)
    print(f"[Etapa 1] FAQ: {len(faq)} perguntas | teste: {len(teste)} paráfrases "
          f"({teste['metodo'].value_counts().to_dict()})")

    # Etapa 2
    print(f"[Etapa 2] backends de pré-processamento disponíveis: {backends_disponiveis()}")
    pp = PreprocessadorTexto(backend="auto")
    exemplos = faq["pergunta"].head(8).tolist()
    pd.DataFrame({"original": exemplos, "preprocessado": [pp(t) for t in exemplos]}).to_csv(
        saida / "exemplos_preprocessamento.csv", index=False)
    for o in exemplos[:3]:
        print(f"   {o!r}\n   -> {pp(o)!r}")

    # Etapas 3 e 5
    df, indisponiveis = executar_benchmark(faq, teste, repeticoes=args.repeticoes)
    df.to_csv(saida / "benchmark.csv", index=False)
    md = para_markdown(df)
    nota = ""
    if indisponiveis:
        nota = f"\n\n> Backends não medidos (não instalados): {', '.join(indisponiveis)}."
    if demo:
        nota += "\n\n> ATENÇÃO: resultado do mini-dataset DEMO; não representa o FaQuAD."
    (saida / "benchmark.md").write_text(md + nota + "\n", encoding="utf-8")
    print("\n[Etapas 3 e 5] resultados:\n")
    print(md + nota)
    print(f"\nArquivos em {saida}/ : benchmark.csv, benchmark.md, exemplos_preprocessamento.csv")


if __name__ == "__main__":
    main()
