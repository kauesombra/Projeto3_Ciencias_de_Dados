"""Comparações pareadas entre os seis modelos no TESTE (usa só as previsões salvas; não reavalia nem retreina).

Uso: python -m src.comparacoes

Como os seis modelos foram avaliados nas MESMAS 1.050 imagens, a comparação é pareada:
  - teste exato de McNemar (binomial) sobre os acertos discordantes de cada par;
  - diferença de F1 macro com IC 95% por bootstrap pareado (2.000 reamostragens, semente 42);
  - IC 95% por bootstrap do F1 macro de cada modelo.
Atenção: são 7 comparações sem correção para múltiplos testes, e cada modelo foi treinado uma única vez
(a variação entre sementes de treino NÃO está medida). Usar como indício, não como prova.
Saídas: resultados/avaliacao_teste/{ic_f1_macro,comparacoes_pareadas,principais_confusoes}.csv
"""
from math import comb

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import config as C

ORD = list(C.EXPERIMENTOS)
PARES = [("CNN-A-128", "CNN-B-128"), ("CNN-A-128", "CNN-A-256"), ("CNN-B-128", "CNN-B-256"),
         ("CNN-A-256", "CNN-B-256"), ("CNN-A-128", "CNN-B-256"), ("MLP-A-128", "MLP-B-128"),
         ("MLP-A-128", "CNN-A-128")]


def f1m(y, p):
    return f1_score(y, p, average="macro", labels=range(C.N_CLASSES), zero_division=0)


def main(B=2000):
    d = C.DIR_RESULTADOS / "avaliacao_teste"
    p = pd.read_csv(d / "previsoes_teste.csv")
    piv = {m: p[p.modelo == m].set_index("arquivo").sort_index() for m in ORD}
    y = piv[ORD[0]].y_real.to_numpy()
    assert all((piv[m].y_real.to_numpy() == y).all() for m in ORD), "modelos avaliados em imagens diferentes"
    pred = {m: piv[m].y_prev.to_numpy() for m in ORD}
    rng = np.random.default_rng(C.SEMENTE)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]

    ic = []
    for m in ORD:
        f = [f1m(y[i], pred[m][i]) for i in idx]
        ic.append(dict(modelo=m, f1_macro=round(f1m(y, pred[m]), 4),
                       ic95_inf=round(np.percentile(f, 2.5), 4), ic95_sup=round(np.percentile(f, 97.5), 4)))
    pd.DataFrame(ic).to_csv(d / "ic_f1_macro.csv", index=False)

    comp = []
    for a, b in PARES:
        ca, cb = pred[a] == y, pred[b] == y
        so_a, so_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
        n, k = so_a + so_b, min(so_a, so_b)
        pv = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
        dif = [f1m(y[i], pred[b][i]) - f1m(y[i], pred[a][i]) for i in idx]
        comp.append(dict(modelo_a=a, modelo_b=b, acertos_so_a=so_a, acertos_so_b=so_b, p_mcnemar=round(pv, 4),
                         dif_f1_b_menos_a=round(f1m(y, pred[b]) - f1m(y, pred[a]), 4),
                         ic95_inf=round(np.percentile(dif, 2.5), 4), ic95_sup=round(np.percentile(dif, 97.5), 4)))
    pd.DataFrame(comp).to_csv(d / "comparacoes_pareadas.csv", index=False)

    conf = []
    for m in ORD:
        e = piv[m][piv[m].y_real != piv[m].y_prev]
        t = e.groupby(["classe_real", "classe_prevista"]).size().sort_values(ascending=False).head(5)
        for (r, pr), n in t.items():
            conf.append(dict(modelo=m, classe_real=r, classe_prevista=pr, n=int(n), erros_totais=len(e)))
    pd.DataFrame(conf).to_csv(d / "principais_confusoes.csv", index=False)
    print(pd.DataFrame(ic).to_string(index=False)); print(); print(pd.DataFrame(comp).to_string(index=False))


if __name__ == "__main__":
    main()
