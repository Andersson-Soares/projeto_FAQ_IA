# FAQ em português: baseline léxica TF-IDF e medição de latência

Projeto em etapas para recuperação de perguntas frequentes (FAQ) em português a partir do
[FaQuAD](https://huggingface.co/datasets/eraldoluis/faquad). Dada uma pergunta alternativa
(paráfrase), o sistema devolve a pergunta canônica mais parecida da base.

| Etapa | O que faz | Onde |
|---|---|---|
| 1 | Coleta e organização do dataset, com paráfrases para teste | `faqia/dados.py` |
| 2 | Pré-processamento: normalização, pontuação, stopwords (spaCy/NLTK) | `faqia/preprocessamento.py` |
| 3 | Baseline léxica: TF-IDF + cosseno | `faqia/tfidf.py` |
| 5 | Tempo de execução e latência das abordagens | `faqia/benchmark.py` |

(A Etapa 4 não estava no escopo pedido e fica reservada, por exemplo, para uma abordagem semântica com embeddings.)

## Como rodar

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords              # backend nltk
python -m spacy download pt_core_news_sm         # opcional: lematização

# coloque train.csv e dev.csv do FaQuAD em data/raw/
python run_pipeline.py --train data/raw/train.csv --dev data/raw/dev.csv
python -m pytest -q
```

Sem argumentos e sem `data/raw/train.csv`, o script usa o mini-dataset de **demonstração**
em `data/demo/` (16 perguntas inventadas, só para testar o código; os números dele não dizem nada sobre o FaQuAD).

## Etapa 1: dataset

- Lê `train.csv` e `dev.csv` (colunas `id, title, context, question, answers`), extrai o texto de `answers`
  (aceita dict, JSON, string de dict e repr de arrays) e remove perguntas duplicadas.
- `data/processed/faq_base.csv`: `id_faq, pergunta, resposta, titulo, contexto, split_original`.
- `data/processed/faq_teste.csv`: `id_teste, id_faq (gabarito), pergunta_original, pergunta_alternativa, metodo`.
- **Paráfrases** têm duas fontes:
  - `--parafrases-externas arquivo.csv` (colunas `pergunta_original`, `pergunta_alternativa`): escritas por
    pessoas ou geradas por um LLM. **É o recomendado para avaliação séria.**
  - Fallback `regras`: reescrita simples (troca do interrogativo, frase de abertura). Mantém quase todas as palavras
    da pergunta original, então **superestima** métodos lexicais como o TF-IDF. Use só para destravar o pipeline.

## Etapa 2: pré-processamento

`PreprocessadorTexto(backend="auto"|"spacy"|"nltk"|"builtin")` aplica, em ordem: NFKC + minúsculas + remoção de URLs →
remoção de pontuação → tokenização → (lematização opcional, só spaCy com `pt_core_news_sm`) → remoção de
stopwords → remoção de acentos. A comparação de stopwords ignora acentos (`não` = `nao`).
Palavras interrogativas (`qual`, `quando`, `como`...) estão nas listas de stopwords; use `manter_stopwords=[...]`
para preservá-las, se quiser testar o efeito.

## Etapa 3: baseline TF-IDF

`BuscadorTFIDF` indexa as perguntas da base e ranqueia por similaridade de cosseno. "TF-IDF direto" é o buscador
sem pré-processador (texto cru). Métricas: `acc@1/3/5` e `MRR@10`. Consultas sem nenhuma palavra em comum
retornam vazio (contam como erro).

## Etapa 5: latência

`resultados/benchmark.csv` e `benchmark.md`, por abordagem:

- `prep_indice_ms` e `fit_ms`: custo único de preparar a base;
- `lat_media/p50/p95/p99_ms`: latência por consulta, uma de cada vez (cenário online, com pré-processamento incluso);
- `lat_prep_ms`: parcela gasta só no pré-processamento da consulta;
- `qps_sequencial` e `qps_lote`: vazão consulta a consulta e em lote.

Abordagens medidas: TF-IDF direto, TF-IDF + pré-processamento (um por backend instalado) e TF-IDF de
n-gramas de caracteres (3 a 5). Backends não instalados são avisados no relatório e pulados.

## Cuidados ao interpretar

- Com poucas centenas de perguntas, todas as latências ficam abaixo de 1 ms. As diferenças entre abordagens são
  pequenas e sensíveis ao hardware; compare entre si, não em valor absoluto.
- A latência do spaCy cresce bastante com `lematizar=True` (carrega o modelo estatístico).
- FaQuAD é um dataset de QA extrativo: as perguntas foram escritas para trechos de texto, não como FAQ. Uma pergunta pode
  ter vizinhas muito parecidas na base, o que limita o teto de acurácia mesmo com bons paráfrases.
