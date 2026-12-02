"""Etapa 1 - Coleta e organização do dataset de FAQ em português (FaQuAD).

Entrada : train.csv e dev.csv do FaQuAD (colunas: id, title, context, question, answers).
Saídas  : data/processed/faq_base.csv   -> base de FAQ (pergunta canônica + resposta)
          data/processed/faq_teste.csv  -> perguntas alternativas (paráfrases) com o id do gabarito

Paráfrases: duas fontes.
  * "externa": arquivo CSV com colunas `pergunta_original` e `pergunta_alternativa`
    (escritas por pessoas ou geradas por um LLM). É a opção recomendada para avaliação séria.
  * "regras": gerador simples baseado em regras (abertura/troca de palavra interrogativa).
    Serve para destravar o pipeline, mas preserva a maior parte das palavras da pergunta
    original e, por isso, tende a SUPERESTIMAR o desempenho de métodos lexicais.
"""
from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path

import pandas as pd

COLUNAS_OBRIGATORIAS = {"question", "answers"}

# Versões do FaQuAD com colunas em português (ex.: id, titulo, contexto, pergunta, respostas)
ALIAS_COLUNAS = {
    "pergunta": "question",
    "respostas": "answers",
    "resposta": "answers",
    "titulo": "title",
    "título": "title",
    "contexto": "context",
}

_RE_TEXTO = re.compile(r"""['"]text['"]\s*:\s*(?:array\()?\s*\[\s*(['"])(.*?)\1\s*[,\]]""", re.S)


def extrair_resposta(valor) -> str:
    """Extrai o texto da resposta do campo `answers` (dict, JSON ou string de dict)."""
    if isinstance(valor, dict):
        d = valor
    else:
        s = str(valor)
        d = None
        for parser in (ast.literal_eval, json.loads):
            try:
                d = parser(s)
                break
            except Exception:
                continue
        if isinstance(d, (list, tuple)):  # ex.: "['texto da resposta']"
            return str(d[0]).strip() if d else ""
        if not isinstance(d, dict):
            m = _RE_TEXTO.search(s)
            return m.group(2).strip() if m else s.strip()
    texto = d.get("text", "")
    if isinstance(texto, str):
        return texto.strip()
    texto = list(texto)
    return str(texto[0]).strip() if texto else ""


def carregar_faquad(train_csv, dev_csv=None) -> pd.DataFrame:
    """Lê train.csv (e dev.csv, se houver) e concatena, marcando o split de origem."""
    partes = []
    for nome, caminho in (("train", train_csv), ("dev", dev_csv)):
        if caminho is None:
            continue
        df = pd.read_csv(caminho).rename(columns=ALIAS_COLUNAS)
        df = df.loc[:, ~df.columns.duplicated()]
        faltando = COLUNAS_OBRIGATORIAS - set(df.columns)
        if faltando:
            raise ValueError(
                f"{caminho}: colunas ausentes {sorted(faltando)} (encontradas: {list(df.columns)})"
            )
        df = df.copy()
        df["split_original"] = nome
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def construir_faq(df: pd.DataFrame) -> pd.DataFrame:
    """Transforma o FaQuAD em uma base de FAQ: uma linha por pergunta canônica."""
    faq = pd.DataFrame(
        {
            "pergunta": df["question"].astype(str).str.strip(),
            "resposta": df["answers"].map(extrair_resposta),
            "titulo": df.get("title", ""),
            "contexto": df.get("context", ""),
            "split_original": df["split_original"],
        }
    )
    faq = faq[(faq["pergunta"].str.len() > 0) & (faq["resposta"].str.len() > 0)]
    faq = faq.drop_duplicates(subset="pergunta", keep="first").reset_index(drop=True)
    faq.insert(0, "id_faq", faq.index)
    return faq


# --------------------------------------------------------------------------- paráfrases
_TROCAS_INICIO = [
    (re.compile(r"^quando\b", re.I), "Em que data"),
    (re.compile(r"^onde\b", re.I), "Em que local"),
    (re.compile(r"^qual é\b", re.I), "Qual seria"),
    (re.compile(r"^quem é\b", re.I), "Quem seria"),
    (re.compile(r"^o que é\b", re.I), "O que significa"),
    (re.compile(r"^como\b", re.I), "De que forma"),
    (re.compile(r"^por que\b", re.I), "Por qual motivo"),
]
_ABERTURAS = [
    "Você poderia me dizer {q}",
    "Gostaria de saber {q}",
    "Tenho uma dúvida: {q}",
    "Pode me explicar {q}",
]


def parafrasear_por_regras(pergunta: str, rng: random.Random) -> str:
    """Paráfrase simples por regras (troca de interrogativo e/ou frase de abertura)."""
    base = pergunta.strip().rstrip("?").strip()
    candidato = None
    for padrao, subst in _TROCAS_INICIO:
        if padrao.search(base):
            candidato = padrao.sub(subst, base, count=1)
            break
    if candidato is None or rng.random() < 0.5:
        corpo = candidato if candidato else base
        candidato = rng.choice(_ABERTURAS).format(q=corpo[:1].lower() + corpo[1:])
    return candidato + "?"


def gerar_conjunto_teste(
    faq: pd.DataFrame,
    n_teste: int | None = None,
    seed: int = 42,
    parafrases_externas: str | Path | None = None,
) -> pd.DataFrame:
    """Gera o conjunto de teste (pergunta alternativa -> id da pergunta canônica)."""
    rng = random.Random(seed)
    externas: dict[str, list[str]] = {}
    if parafrases_externas:
        ext = pd.read_csv(parafrases_externas)
        for col in ("pergunta_original", "pergunta_alternativa"):
            if col not in ext.columns:
                raise ValueError(f"{parafrases_externas}: coluna '{col}' ausente")
        for orig, alt in zip(ext["pergunta_original"], ext["pergunta_alternativa"]):
            if pd.notna(orig) and pd.notna(alt):
                externas.setdefault(str(orig).strip(), []).append(str(alt).strip())
        desconhecidas = set(externas) - set(faq["pergunta"])
        if desconhecidas:
            print(f"[dados] aviso: {len(desconhecidas)} pergunta(s) original(is) do arquivo externo "
                  f"não existem na base e foram ignoradas")

    if n_teste is not None and n_teste < len(faq):
        amostra = faq.sample(n=n_teste, random_state=seed)
    else:
        amostra = faq

    linhas = []
    for _, r in amostra.iterrows():
        alternativas = [(a, "externa") for a in externas.get(r["pergunta"], [])]
        if not alternativas:
            alternativas = [(parafrasear_por_regras(r["pergunta"], rng), "regras")]
        for texto, metodo in alternativas:
            linhas.append(
                {
                    "id_faq": int(r["id_faq"]),
                    "pergunta_original": r["pergunta"],
                    "pergunta_alternativa": texto,
                    "metodo": metodo,
                }
            )
    teste = pd.DataFrame(linhas)
    teste.insert(0, "id_teste", range(len(teste)))
    return teste


def preparar_dataset(
    train_csv,
    dev_csv=None,
    saida_dir="data/processed",
    n_teste: int | None = None,
    seed: int = 42,
    parafrases_externas=None,
):
    """Executa a Etapa 1 completa e salva os CSVs processados."""
    saida = Path(saida_dir)
    saida.mkdir(parents=True, exist_ok=True)
    bruto = carregar_faquad(train_csv, dev_csv)
    faq = construir_faq(bruto)
    teste = gerar_conjunto_teste(faq, n_teste, seed, parafrases_externas)
    faq.to_csv(saida / "faq_base.csv", index=False, encoding="utf-8")
    teste.to_csv(saida / "faq_teste.csv", index=False, encoding="utf-8")
    return faq, teste