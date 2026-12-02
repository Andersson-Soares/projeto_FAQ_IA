"""Etapa 5 - Medição de tempo de execução / latência das abordagens.

Para cada abordagem mede:
  * prep_indice_ms : tempo para pré-processar a base de FAQ inteira (uma vez)
  * fit_ms         : tempo para ajustar o TF-IDF e construir a matriz
  * lat_*_ms       : latência por consulta, uma de cada vez (cenário online),
                     incluindo pré-processamento + vetorização + ranqueamento
  * lat_prep_ms    : parcela da latência gasta só no pré-processamento da consulta
  * lote_*         : tempo/vazão processando todas as consultas de uma vez
Qualidade (acc@k, MRR) é calculada junto, para comparar custo x benefício.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .preprocessamento import PreprocessadorTexto, backends_disponiveis
from .tfidf import BuscadorTFIDF, avaliar


def definir_abordagens():
    """Retorna (abordagens, indisponíveis). Cada abordagem: (nome, backend_prep|None, kwargs)."""
    disponiveis = backends_disponiveis()
    abordagens = [("tfidf_direto", None, {})]
    for b in ("builtin", "nltk", "spacy"):
        if b in disponiveis:
            abordagens.append((f"tfidf_preproc_{b}", b, {}))
    abordagens.append(
        ("tfidf_char3-5_preproc_builtin", "builtin", dict(analyzer="char_wb", ngram_range=(3, 5)))
    )
    indisponiveis = [b for b in ("nltk", "spacy") if b not in disponiveis]
    return abordagens, indisponiveis


def _medir(fn, consultas, repeticoes, warmup):
    for q in consultas[:warmup]:
        fn(q)
    tempos = []
    for _ in range(repeticoes):
        for q in consultas:
            t0 = time.perf_counter()
            fn(q)
            tempos.append((time.perf_counter() - t0) * 1e3)
    return np.asarray(tempos)


def executar_benchmark(faq: pd.DataFrame, teste: pd.DataFrame, repeticoes: int = 5,
                       warmup: int = 20, k: int = 5):
    consultas = teste["pergunta_alternativa"].tolist()
    gabarito = teste["id_faq"].tolist()
    abordagens, indisponiveis = definir_abordagens()
    # aquecimento: o primeiro fit/transform do scikit-learn paga custos únicos (imports,
    # alocações) que não pertencem a nenhuma abordagem em particular
    for _ in range(2):
        BuscadorTFIDF().fit(faq["pergunta"], faq["id_faq"]).buscar_lote(consultas[:5], k)
    linhas = []
    for nome, backend, kw in abordagens:
        prep = PreprocessadorTexto(backend=backend) if backend else None
        buscador = BuscadorTFIDF(preprocessador=prep, **kw).fit(faq["pergunta"], faq["id_faq"])

        qualidade = avaliar(buscador, consultas, gabarito)
        lat = _medir(lambda q: buscador.buscar(q, k), consultas, repeticoes, warmup)
        lat_prep = _medir(prep, consultas, repeticoes, warmup) if prep else np.zeros(1)

        lote = []
        for _ in range(repeticoes):
            t0 = time.perf_counter()
            buscador.buscar_lote(consultas, k)
            lote.append(time.perf_counter() - t0)
        lote_s = float(np.median(lote))

        linhas.append(
            {
                "abordagem": nome,
                "backend_prep": backend or "-",
                "n_faq": len(faq),
                "n_consultas": len(consultas),
                **{m: round(v, 4) for m, v in qualidade.items()},
                "prep_indice_ms": round(buscador.tempo_prep_indice_s * 1e3, 3),
                "fit_ms": round(buscador.tempo_fit_s * 1e3, 3),
                "lat_prep_ms": round(float(lat_prep.mean()), 4),
                "lat_media_ms": round(float(lat.mean()), 4),
                "lat_p50_ms": round(float(np.percentile(lat, 50)), 4),
                "lat_p95_ms": round(float(np.percentile(lat, 95)), 4),
                "lat_p99_ms": round(float(np.percentile(lat, 99)), 4),
                "qps_sequencial": round(1e3 / float(lat.mean()), 1),
                "lote_total_ms": round(lote_s * 1e3, 3),
                "qps_lote": round(len(consultas) / lote_s, 1),
            }
        )
    return pd.DataFrame(linhas), indisponiveis


def para_markdown(df: pd.DataFrame) -> str:
    cab = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    corpo = ["| " + " | ".join(str(v) for v in linha) + " |" for linha in df.itertuples(index=False)]
    return "\n".join([cab, sep, *corpo])
