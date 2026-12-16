from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

p=argparse.ArgumentParser()
p.add_argument('--resultados',type=Path,default=Path(__file__).resolve().parent/'resultados')
p.add_argument('--saida',type=Path,default=None)
p.add_argument('--idioma',choices=['pt','en'],default='pt')
a=p.parse_args()
if a.saida is None:
    a.saida=Path(__file__).resolve().parent/('figuras_artigo' if a.idioma=='pt' else 'figuras_artigo_en')
a.saida.mkdir(parents=True,exist_ok=True)
def tr(en, pt):
    return pt if a.idioma=='pt' else en
def read(name):
    path=a.resultados/name
    if not path.exists(): path=a.resultados/'cenario_semantico'/name
    return pd.read_csv(path)
plt.rcParams.update({'font.family':'serif','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
methods=['TF-IDF','Word2Vec Mean','Word2Vec IDF']; labels=['TF-IDF','W2V Mean','W2V IDF']; styles=['-','--',':']; markers=['o','s','^']
b=read('benchmark_cenarios.csv'); c=read('caracteristicas_cenarios.csv'); r=read('rankings_cenarios.csv'); l=read('latencias_individuais.csv'); main=read('benchmark_comparativo.csv')
def save(fig,name):
    fig.tight_layout(); fig.savefig(a.saida/(name+'.pdf')); fig.savefig(a.saida/(name+'.png'),dpi=600); plt.close(fig)
fig,ax=plt.subplots(figsize=(3.45,4.2)); ax.axis('off')
steps=[(tr('FaQuAD adapted to FAQ retrieval\n898 canonical questions','FaQuAD adaptado para recuperação de FAQ\n898 perguntas canônicas'),.92),(tr('Shared preprocessing\nNLTK; accents retained','Pré-processamento comum\nNLTK; acentos preservados'),.75),(tr('Three retrieval methods\nTF-IDF / W2V Mean / W2V IDF','Três métodos de recuperação\nTF-IDF / W2V Mean / W2V IDF'),.58),(tr('Evaluation\n898 rule-based queries\n100 paired queries per scenario (A/B)','Avaliação\n898 consultas geradas por regras\n100 consultas pareadas por cenário (A/B)'),.37),(tr('Recall@k, Hit Rate@k, MRR@10\nLatency (main experiment only)','Recall@k, Hit Rate@k, MRR@10\nLatência (apenas experimento principal)'),.13)]
for i,(s,y) in enumerate(steps):
    ax.text(.5,y,s,ha='center',va='center',transform=ax.transAxes,bbox=dict(boxstyle='round,pad=.5',fc='white',ec='black'))
    if i: ax.annotate('',xy=(.5,y+.075),xytext=(.5,steps[i-1][1]-.075),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=.8))
save(fig,'01_workflow')
# ==========================================================
# Figura 02 - Distribuição acumulada do índice de Jaccard
# ==========================================================

fig, ax = plt.subplots(figsize=(3.45, 2.95))

for sc, lab, ls in zip(
    ['A_regras', 'B_semantico'],
    [
        tr('A: Rule-based', 'A: Regras linguísticas'),
        tr('B: Semantic', 'B: Reformulações semânticas')
    ],
    styles
):
    x = np.sort(
        c.loc[c.cenario == sc, 'jaccard']
    )

    ax.step(
        np.r_[0, x, 1],
        np.r_[0, np.arange(1, len(x) + 1) / len(x), 1],
        where='post',
        label=lab,
        linestyle=ls
    )

ax.set(
    xlabel=tr(
        'Jaccard similarity',
        'Similaridade de Jaccard'
    ),
    ylabel=tr(
        'Empirical cumulative probability',
        'Probabilidade acumulada empírica'
    ),
    xlim=(0, 1),
    ylim=(0, 1.02)
)

# Legenda externa, acima do gráfico
ax.legend(
    loc='lower center',
    bbox_to_anchor=(0.5, 1.02),
    ncol=1,
    fontsize=7,
    frameon=False,
    handlelength=2
)

save(fig, '02_jaccard_ecdf')
fig,ax=plt.subplots(figsize=(7.05,2.8)); metrics=['hit_rate@1','hit_rate@3','hit_rate@5','mrr@10']; x=np.arange(8)
for i,(m,lab) in enumerate(zip(methods,labels)):
    vals=[b.loc[(b.abordagem==m)&(b.cenario==sc),k].iloc[0] for sc in ['A_regras','B_semantico'] for k in metrics]; ax.bar(x+(i-1)*.24,vals,.24,label=lab,hatch=['','//','..'][i],edgecolor='black',linewidth=.35)
ax.set_xticks(x,['Hit@1','Hit@3','Hit@5','MRR@10']*2); ax.set_ylim(0,1.15); ax.set_ylabel(tr('Score','Valor da métrica')); ax.axvline(3.5,color='gray',lw=.6); ax.text(1.5,1.055,tr('A: Rule-based','A: Regras linguísticas'),ha='center'); ax.text(5.5,1.055,tr('B: Semantic','B: Reformulações semânticas'),ha='center'); ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.17),frameon=False);save(fig,'03_effectiveness')
fig,ax=plt.subplots(figsize=(3.45,2.55))
for m,lab,ls in zip(methods,labels,styles):
    x=np.sort(l.loc[l.abordagem==m,'latencia_ms']); ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=lab,linestyle=ls)
# ==========================================================
# Figura de distribuição acumulada das latências (ECDF)
# ==========================================================

fig, ax = plt.subplots(figsize=(3.45, 2.85))

for m, lab, ls in zip(methods, labels, styles):
    x = np.sort(
        l.loc[l.abordagem == m, 'latencia_ms']
    )

    ax.step(
        x,
        np.arange(1, len(x) + 1) / len(x),
        where='post',
        label=lab,
        linestyle=ls
    )

ax.set_xscale('log')

ax.set(
    xlabel=tr(
        'Query latency (ms, log scale)',
        'Latência da consulta (ms, escala log)'
    ),
    ylabel=tr(
        'Empirical cumulative probability',
        'Probabilidade acumulada empírica'
    ),
    ylim=(0, 1.02)
)

# Legenda horizontal acima da área do gráfico
ax.legend(
    loc='lower center',
    bbox_to_anchor=(0.5, 1.02),
    ncol=3,
    frameon=False,
    fontsize=7,
    columnspacing=0.8,
    handlelength=1.8
)

save(fig, '04_latency_ecdf')
fig,ax=plt.subplots(figsize=(3.45,2.65)); merged=r.merge(c,left_on=['cenario','id_teste'],right_on=['cenario','id_amostra'],validate='many_to_one'); merged['bin']=pd.cut(merged.jaccard,[-.001,.25,.5,.75,1],include_lowest=True); counts=merged.drop_duplicates(['cenario','id_teste']).groupby('bin',observed=False).size()
for m,lab,ls,mk in zip(methods,labels,styles,markers):
    y=merged[merged.abordagem==m].groupby('bin',observed=False)['hit_rate@1'].mean(); ax.plot(range(4),y,ls,marker=mk,label=lab)
ax.set_xticks(range(4),[f'{s}\n(n={n})' for s,n in zip(['[0,.25]','(.25,.5]','(.5,.75]','(.75,1]'],counts)]);ax.set(xlabel=tr('Jaccard interval (pooled A/B)','Intervalo de Jaccard (A/B combinados)'),ylabel='Hit Rate@1',ylim=(0,1.05));ax.legend(frameon=False,loc='lower right');save(fig,'05_lexical_overlap')
fig, ax = plt.subplots(figsize=(3.45, 2.55))

offsets = {
    'TF-IDF': (-6, -12),
    'Word2Vec Mean': (-8, -12),
    'Word2Vec IDF': (8, -22)
}

for m, lab, mk in zip(methods, labels, markers):
    d = main[main.abordagem == m].iloc[0]
    x = d.lat_media_ms
    y = d['hit_rate@1']

    ax.scatter(x, y, marker=mk, label=lab)

    ax.annotate(
        lab,
        (x, y),
        xytext=offsets[m],
        textcoords='offset points',
        fontsize=7,
        ha='left' if m == 'Word2Vec IDF' else 'right'
    )

ax.set(
    xlabel='Latência média da consulta (ms)'
        if a.idioma == 'pt'
        else 'Mean query latency (ms)',
    ylabel='Hit Rate@1',
    xlim=(0, 1.15),
    ylim=(0, 1.04)
)

save(fig, '06_tradeoff')

