# Avaliação de Representações Vetoriais Baseadas em Word2Vec para Recuperação Semântica de Perguntas Frequentes em Português

Projeto desenvolvido na disciplina de Inteligência Artificial do Programa de Pós-Graduação em Ciência da Computação da Universidade Federal do Agreste de Pernambuco (UFAPE).

**Autores:** Kenneth Yan Santana Oliveira e José Andersson Soares da Silva.

## 1. Objetivo

Comparar a eficácia de recuperação e a eficiência computacional de três representações vetoriais aplicadas a perguntas frequentes (FAQ) em português:

- **TF-IDF:** representação lexical por unigramas, com ponderação pela frequência inversa dos documentos.
- **Word2Vec Mean:** média aritmética dos embeddings de palavras.
- **Word2Vec IDF:** média dos embeddings ponderada pela frequência inversa dos documentos.

Dada uma consulta em linguagem natural, o sistema recupera e ordena perguntas canônicas por similaridade cosseno. As respostas de referência são associadas às perguntas recuperadas; não há geração de respostas pelo sistema.

## 2. Dados e metodologia

A base foi construída a partir do [FaQuAD](https://huggingface.co/datasets/eraldoluis/faquad), originalmente destinado à compreensão de leitura no domínio do ensino superior brasileiro. As partições de treinamento e desenvolvimento foram adaptadas para uma coleção de **898 perguntas canônicas e respectivas respostas**.

O pré-processamento comum utiliza NLTK, normalização Unicode NFKC, minúsculas, remoção de URLs e pontuação e filtragem de stopwords, preservando expressões interrogativas e de negação. Acentos são mantidos; não se aplica lematização ou stemming. O modelo Word2Vec é utilizado sem ajuste fino.

### Experimento principal

- 898 consultas alternativas geradas por regras linguísticas.
- 3 métodos de recuperação, totalizando 2.694 rankings.
- Recall@k e Hit Rate@k para k = 1, 3 e 5 e MRR@10.
- Avaliação de cobertura vocabular, indexação, latência e vazão sequencial estimada.
- 20 consultas de aquecimento por método, cinco repetições de 898 consultas e 4.490 medições de latência por método.
- Semente 42; uma thread para bibliotecas numéricas.

As perguntas equivalentes de identificadores 622 e 874 permaneceram na coleção e foram consideradas conjuntamente no gabarito de relevância. Uma observação duplicada foi retirada dos testes inferenciais do experimento principal (897 pares), sem alterar as métricas descritivas (898 consultas).

### Experimento complementar: reformulações semânticas

Selecionaram-se 100 perguntas de 897 registros elegíveis, sem reposição e com semente 42. A mesma amostra e a mesma coleção de recuperação foram utilizadas em ambos os cenários:

- **A — Regras linguísticas:** consultas selecionadas do experimento principal.
- **B — Reformulações semânticas:** consultas com alterações lexicais e sintáticas mais amplas, geradas com auxílio de um modelo de linguagem e revisadas individualmente por um avaliador humano com assistência de IA. Das 100 propostas, 84 foram aprovadas sem alterações e 16 foram corrigidas e aprovadas.

O experimento complementar contém 100 consultas por cenário e 600 rankings, sem novas medições de latência. A análise estatística emprega o teste exato bilateral de McNemar sobre Hit Rate@1, com correção de Bonferroni por família de três comparações e nível de significância de 5%.

## 3. Estrutura do projeto

Estrutura de referência dos arquivos locais utilizados no estudo (a organização dos resultados no GitHub pode ser concluída em etapas):

```text
projeto_FAQ_IA/
├── faqia/                         # Módulos de implementação
│   ├── dados.py
│   ├── preprocessamento.py
│   ├── tfidf.py
│   ├── word2vec.py
│   ├── word2vec_loader.py
│   ├── sentence_embedding.py
│   ├── retrieval.py
│   ├── evaluation.py
│   ├── pipeline.py
│   └── benchmark.py
├── data/
│   ├── raw/                        # Dados originais
│   └── processed/                  # Base, consultas e cenários
│       ├── faq_base.csv
│       ├── faq_teste.csv
│       └── cenario_semantico/
├── models/word2vec/                # Modelo externo, obtido separadamente
├── tests/                          # Testes unitários
├── resultados/
│   ├── analise_erros/
│   └── cenario_semantico/
├── figuras_artigo/
├── artigo/                         # Artigo e fontes LaTeX
├── analisar_cobertura.py
├── analisar_erros.py
├── benchmark_comparativo.py
├── benchmark_cenario_semantico.py
├── preparar_cenario_semantico.py
├── validar_cenario_semantico.py
├── gerar_figuras_artigo.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## 4. Instalação

O ambiente experimental foi executado em Python 3.12.8, Windows 11 e CPU AMD Ryzen 5 3500U. Consulte os arquivos de metadados para as versões das bibliotecas e as condições de execução.

Clone o repositório e, no diretório do projeto, crie o ambiente virtual:

```bash
python -m venv .venv
```

Ativação no Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Em Linux/macOS:

```bash
source .venv/bin/activate
```

Instale as dependências e os recursos linguísticos:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
```

### Modelo pré-treinado

Utiliza-se o [NILC Word2Vec Skip-Gram 100d](https://huggingface.co/nilc-nlp/word2vec-skip-gram-100d), com 100 dimensões e 929.606 entradas vocabulares no experimento. Os arquivos do modelo são externos ao Git e devem ser obtidos da fonte original.

Baixe `embeddings.safetensors` e `vocab.txt` da página do modelo e coloque-os em:

```text
models/word2vec/
├── embeddings.safetensors
└── vocab.txt
```

Alternativamente, execute na raiz do projeto, em ambiente com `huggingface_hub` instalado:

```python
from huggingface_hub import hf_hub_download

for filename in ["embeddings.safetensors", "vocab.txt"]:
    hf_hub_download(
        repo_id="nilc-nlp/word2vec-skip-gram-100d",
        filename=filename,
        local_dir="models/word2vec",
    )
```

O modelo é distribuído pelos responsáveis pelo NILC sob as condições indicadas em sua página (CC BY 4.0). Observe também as condições de uso dos dados de origem.

## 5. Reprodução dos experimentos

Execute os scripts a partir da raiz do projeto, após instalar as dependências e disponibilizar o modelo.

Para repetir a avaliação do artigo, **priorize os CSVs processados definitivos e a amostra semântica validada**, preservando seus identificadores e rótulos de relevância. Não é necessário gerar novas paráfrases por IA.

| Etapa | Script | Finalidade |
|---|---|---|
| Construção da base (se necessário) | `run_pipeline.py` | Preparação dos dados a partir do FaQuAD |
| Cobertura vocabular | `analisar_cobertura.py` | Cobertura e tokens OOV |
| Experimento principal | `benchmark_comparativo.py` | Eficácia e latência dos três métodos |
| Diagnóstico de erros | `analisar_erros.py` | Sobreposição lexical, OOV, IDF e comparações pareadas |
| Preparação dos cenários (se necessário) | `preparar_cenario_semantico.py` | Seleção da amostra e preparação das consultas |
| Validação (se necessário) | `validar_cenario_semantico.py` | Verificação de integridade e revisão das paráfrases |
| Experimento complementar | `benchmark_cenario_semantico.py` | Avaliação dos cenários A/B e McNemar |
| Figuras | `gerar_figuras_artigo.py` | Gráficos em PDF e PNG |

Os pontos de entrada da avaliação e da geração de figuras são:

```bash
python benchmark_comparativo.py
python analisar_erros.py
python benchmark_cenario_semantico.py
python gerar_figuras_artigo.py --idioma pt
```

Para produzir as figuras em inglês:

```bash
python gerar_figuras_artigo.py --idioma en
```

Os comandos acima indicam os pontos de entrada do fluxo padrão. Confira no código os argumentos e caminhos de entrada/saída da revisão disponível, especialmente a localização do CSV semântico validado. Caso seja preciso preparar novamente a base ou a amostra, preserve os arquivos usados no artigo antes de executar scripts de preparação.

**Nota:** os resultados de latência registrados no estudo são medições originais, dependentes do hardware, do sistema operacional e da carga do computador. Novas execuções podem produzir tempos diferentes.

### Testes unitários

```bash
python -m pytest -q
```

## 6. Resultados principais

### Experimento principal (898 consultas)

| Método | Recall@1 | Hit Rate@1 | Hit Rate@3 | Hit Rate@5 | MRR@10 | Latência média (ms) |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 99,44% | **99,55%** | **100%** | **100%** | **0,9978** | 0,9442 |
| Word2Vec Mean | 96,88% | 96,99% | 98,33% | 98,44% | 0,9767 | **0,3740** |
| Word2Vec IDF | 95,10% | 95,21% | 97,55% | 98,00% | 0,9643 | 0,3840 |

O TF-IDF apresentou a maior eficácia em consultas de elevada sobreposição lexical. As diferenças de Hit Rate@1 entre os métodos foram significativas após a correção de Bonferroni. Em contrapartida, Word2Vec Mean e Word2Vec IDF apresentaram reduções observadas de 60,39% e 59,33% na latência média em relação ao TF-IDF, respectivamente.

A latência caracteriza as implementações e o ambiente avaliados; não se realizou teste inferencial de latência.

### Experimento complementar (100 consultas por cenário)

| Característica | Cenário A | Cenário B |
|---|---:|---:|
| Jaccard médio | 0,7253 | 0,1499 |
| Preservação lexical média | 95,67% | 28,20% |
| Cobertura Word2Vec por token | 99,06% | 99,14% |

| Método | Hit Rate@1 – A | Hit Rate@1 – B | Hit Rate@3 – B | Hit Rate@5 – B | MRR@10 – B |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 99% | 26% | 44% | 50% | 0,3628 |
| Word2Vec Mean | 100% | **36%** | **52%** | **55%** | **0,4489** |
| Word2Vec IDF | 99% | 35% | 46% | 52% | 0,4274 |

Todos os métodos apresentaram redução estatisticamente significativa de Hit Rate@1 entre os cenários. No cenário B, as estratégias Word2Vec tiveram resultados numericamente superiores, mas as comparações entre os métodos não foram estatisticamente significativas após Bonferroni. A menor degradação das variantes Word2Vec constitui uma observação descritiva, não uma demonstração de superioridade ou equivalência.

## 7. Resultados, figuras e artigo

Os resultados do estudo foram produzidos nos arquivos:

- `benchmark_comparativo.csv` — métricas do experimento principal;
- `latencias_individuais.csv` — medições individuais;
- `rankings_detalhados.csv` — rankings por consulta;
- `cobertura_word2vec.csv` — cobertura vocabular;
- `metadados_experimento.json` — configuração experimental;
- `analise_erros/` — relatórios diagnósticos;
- `cenario_semantico/benchmark_cenarios.csv` — métricas do experimento complementar;
- `cenario_semantico/mcnemar_cenarios.csv` e `mcnemar_metodos_cenario_b.csv` — testes de McNemar;
- `cenario_semantico/metadados_benchmark_cenarios.json` — metadados do experimento complementar.

Esses arquivos correspondem à estrutura local de `resultados/`; a organização dos relatórios no repositório está sendo consolidada. As figuras são geradas a partir dos dados registrados, sem necessidade de repetir as medições de latência.

O artigo em português, com metodologia, resultados, discussão e referências completas, acompanha a entrega da disciplina. A versão PDF e as fontes LaTeX devem ser consultadas na pasta `artigo/`, conforme disponibilização no repositório.

## 8. Limitações

- As consultas são derivadas das perguntas canônicas, e não coletadas de usuários reais.
- As paráfrases semânticas foram revisadas por um único avaliador, sem mensuração de concordância entre avaliadores.
- Jaccard e preservação lexical não são medidas diretas de equivalência semântica.
- Utilizou-se uma coleção específica, um modelo Word2Vec e duas estratégias de agregação; não foram avaliados modelos contextuais nem métodos híbridos.
- As condições de latência se restringem ao ambiente testado e ao processamento sequencial.
- As comparações inferenciais são limitadas ao Hit Rate@1; não houve teste específico de interação entre método e cenário.

## 9. Referências e créditos

- Sayama, H. F.; de Araujo, A. V.; Fernandes, E. R. **FaQuAD: Reading Comprehension Dataset in the Domain of Brazilian Higher Education.** BRACIS, 2019. [Dataset](https://huggingface.co/datasets/eraldoluis/faquad).
- Mikolov, T. et al. **Efficient Estimation of Word Representations in Vector Space.** 2013. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781).
- Hartmann, N. et al. **Portuguese Word Embeddings: Evaluating on Word Analogies and Natural Language Tasks.** 2017. [ACL Anthology](https://aclanthology.org/W17-6615/).
- NILC. [Modelo Word2Vec Skip-Gram 100d](https://huggingface.co/nilc-nlp/word2vec-skip-gram-100d).
- Salton, G.; Buckley, C. **Term-weighting approaches in automatic text retrieval.** Information Processing & Management, 1988.

As demais referências estão no artigo. O código e os resultados deste projeto foram desenvolvidos no contexto da disciplina de Inteligência Artificial da UFAPE. Os recursos externos permanecem sujeitos às respectivas condições de uso e atribuição.
