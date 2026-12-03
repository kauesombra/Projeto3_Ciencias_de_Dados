"""Avaliação dos seis modelos salvos (SEM retreinar e SEM reajustar nada).

Uso:
    # Validação (pode rodar a qualquer momento; serve para conferir o pipeline):
    python -m src.avaliar --particao validacao

    # TESTE: só depois de fechar TODAS as escolhas. Rodar uma única vez.
    python -m src.avaliar --particao teste --confirmo-avaliacao-final

Opções úteis:
    --modelos MLP-A-128 CNN-A-128   avalia só alguns (as previsões ficam em cache por modelo)
    --refazer                       ignora o cache e prevê de novo

Saídas em resultados/avaliacao_<particao>/:
    previsoes_<particao>.csv         arquivo, classe real/prevista, confiança, probabilidades
    metricas_por_classe.csv          precisão, recall, F1 e suporte por modelo e classe (+ acurácia e F1 macro)
    tabela_comparativa.csv           desempenho (validação e esta partição) e custo, para a tabela do artigo
    painel_matrizes_contagens.png    matriz de cada modelo (reais nas linhas, previstas nas colunas)
    painel_matrizes_normalizadas.png mesma matriz, normalizada por classe real
    erros_<modelo>.png               até 6 erros do modelo de maior F1 macro de VALIDAÇÃO
    erros_<modelo>.csv               os mesmos erros em tabela
Divisão por zero (classe nunca prevista): precisão = 0 (zero_division=0), documentado.
Regra de escolha dos erros: os 6 erros com MAIOR confiança do modelo (os mais instrutivos).
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from . import config as C

ORDEM = list(C.EXPERIMENTOS)  # MLP-A-128, MLP-B-128, CNN-A-128, CNN-B-128, CNN-A-256, CNN-B-256


def prever(nome, particao, dir_saida, refazer):
    """Gera (ou lê do cache) as previsões de um modelo salvo."""
    arq = dir_saida / "cache" / f"{nome}.csv"
    if arq.exists() and not refazer:
        return pd.read_csv(arq)
    import keras
    from .datasets import carregar_particao, montar_dataset
    _, res = C.EXPERIMENTOS[nome]
    modelo = keras.models.load_model(C.DIR_MODELOS / f"{nome}.keras")
    df = carregar_particao(particao)
    prob = modelo.predict(montar_dataset(particao, res, 64), verbose=0)
    out = pd.DataFrame({"modelo": nome, "arquivo": df["arquivo"], "classe_real": df["classe"], "y_real": df["y"]})
    out["y_prev"] = prob.argmax(1)
    out["classe_prevista"] = [C.CLASSES[i] for i in out["y_prev"]]
    out["confianca"] = prob.max(1)
    out["correto"] = out["y_real"] == out["y_prev"]
    for i, c in enumerate(C.CLASSES):
        out[f"p_{c}"] = prob[:, i]
    arq.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(arq, index=False)
    return out


def metricas(prev):
    linhas, resumo = [], {}
    for nome, d in prev.items():
        y, p = d["y_real"].to_numpy(), d["y_prev"].to_numpy()
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(C.N_CLASSES), zero_division=0)
        for i, c in enumerate(C.CLASSES):
            linhas.append(dict(modelo=nome, classe=c, precisao=pr[i], recall=rc[i], f1=f1[i], suporte=int(sup[i])))
        acc, f1m = accuracy_score(y, p), f1_score(y, p, average="macro", labels=range(C.N_CLASSES), zero_division=0)
        linhas.append(dict(modelo=nome, classe="acuracia", f1=acc, suporte=len(y)))
        linhas.append(dict(modelo=nome, classe="f1_macro", f1=f1m, suporte=len(y)))
        resumo[nome] = (acc, f1m)
    return pd.DataFrame(linhas), resumo


def tabela_comparativa(resumo, particao):
    exp = pd.read_csv(C.ARQ_EXPERIMENTOS).set_index("nome")
    linhas = []
    for nome in prev_ordem(resumo):
        h = pd.read_csv(C.DIR_HISTORICOS / f"{nome}.csv")
        e = exp.loc[nome]
        linhas.append(dict(
            modelo=nome, parametros=int(e["parametros"]), tamanho_modelo_mb=e["tamanho_modelo_mb"],
            epocas_executadas=int(e["epocas_executadas"]), epoca_checkpoint=int(e["epoca_checkpoint"]),
            val_f1_macro=e["val_f1_macro"], val_acuracia=e["val_acuracia_no_checkpoint"],
            **{f"{particao}_acuracia": round(resumo[nome][0], 4), f"{particao}_f1_macro": round(resumo[nome][1], 4)},
            tempo_total_s=e["tempo_total_s"], tempo_medio_epoca_s=e["tempo_medio_epoca_s"],
            tempo_mediano_epoca_s=round(float(h["tempo_epoca_s"].median()), 1), lote=int(e["lote"])))
    return pd.DataFrame(linhas)


def prev_ordem(d):
    return [n for n in ORDEM if n in d]


def paineis_matrizes(prev, dir_saida, particao):
    nomes = prev_ordem(prev)
    for tipo, fmt in (("contagens", "d"), ("normalizadas", ".2f")):
        fig, axs = plt.subplots(2, 3, figsize=(18, 11))
        for ax, nome in zip(axs.ravel(), nomes):
            d = prev[nome]
            cm = confusion_matrix(d["y_real"], d["y_prev"], labels=range(C.N_CLASSES))   # linhas = real
            m = cm if tipo == "contagens" else cm / cm.sum(1, keepdims=True)
            ax.imshow(m, cmap="Blues", vmin=0, vmax=None if tipo == "contagens" else 1)
            ax.set_title(f"{nome} (F1 macro {f1_score(d['y_real'], d['y_prev'], average='macro', zero_division=0):.3f})", fontsize=11)
            ax.set_xticks(range(C.N_CLASSES)); ax.set_yticks(range(C.N_CLASSES))
            ax.set_xticklabels(C.CLASSES, rotation=60, ha="right", fontsize=7); ax.set_yticklabels(C.CLASSES, fontsize=7)
            ax.set_xlabel("Prevista"); ax.set_ylabel("Real")
            lim = m.max() / 2
            for i in range(C.N_CLASSES):
                for j in range(C.N_CLASSES):
                    ax.text(j, i, format(m[i, j], fmt), ha="center", va="center", fontsize=6.5,
                            color="white" if m[i, j] > lim else "black")
        for ax in axs.ravel()[len(nomes):]:
            ax.axis("off")
        fig.suptitle(f"Matrizes de confusão ({particao}) - {'contagens' if tipo == 'contagens' else 'normalizadas por classe real'}",
                     fontsize=14)
        fig.text(0.01, 0.005, "Fonte: NWPU-RESISC45 (Cheng et al., 2017); elaboração própria.", fontsize=8)
        plt.tight_layout(); plt.savefig(dir_saida / f"painel_matrizes_{tipo}.png", dpi=130); plt.close()


def erros_melhor_modelo(prev, dir_saida, particao):
    exp = pd.read_csv(C.ARQ_EXPERIMENTOS).set_index("nome")
    cand = [n for n in prev_ordem(prev)]
    melhor = max(cand, key=lambda n: exp.loc[n, "val_f1_macro"])    # escolhido pela VALIDAÇÃO
    d = prev[melhor]
    erros = d[~d["correto"]].sort_values("confianca", ascending=False).head(6)
    erros[["modelo", "arquivo", "classe_real", "classe_prevista", "confianca"]].to_csv(dir_saida / f"erros_{melhor}.csv", index=False)
    n_err = int((~d["correto"]).sum())
    print(f"Modelo de maior F1 macro de validação: {melhor} | erros em {particao}: {n_err} de {len(d)}")
    if erros.empty:
        print("Nenhum erro: registrar no artigo."); return melhor
    n = len(erros); cols = min(3, n); lin = int(np.ceil(n / cols))
    fig, axs = plt.subplots(lin, cols, figsize=(cols * 3.8, lin * 4.4), squeeze=False)
    for ax, (_, r) in zip(axs.ravel(), erros.iterrows()):
        ax.imshow(Image.open(C.RAIZ / r["arquivo"]).convert("RGB")); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"real: {r['classe_real']}\nprevista: {r['classe_prevista']} (conf. {r['confianca']:.2f})", fontsize=9)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"{melhor}: {n} dos erros de {particao} de maior confiança (total de erros: {n_err})", fontsize=11)
    plt.tight_layout(h_pad=2.5); plt.savefig(dir_saida / f"erros_{melhor}.png", dpi=130); plt.close()
    return melhor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particao", choices=["validacao", "teste"], default="validacao")
    ap.add_argument("--confirmo-avaliacao-final", action="store_true",
                    help="obrigatório para usar o TESTE (só depois de fechar todas as escolhas)")
    ap.add_argument("--modelos", nargs="+", choices=ORDEM, default=ORDEM)
    ap.add_argument("--refazer", action="store_true")
    a = ap.parse_args()
    if a.particao == "teste" and not a.confirmo_avaliacao_final:
        sys.exit("O TESTE só deve ser usado uma vez, ao final. Se todas as escolhas estão fechadas, rode com "
                 "--confirmo-avaliacao-final.")
    dir_saida = C.DIR_RESULTADOS / f"avaliacao_{a.particao}"
    dir_saida.mkdir(parents=True, exist_ok=True)

    prev = {}
    for nome in a.modelos:
        print("Avaliando", nome, "em", a.particao, "...", flush=True)
        prev[nome] = prever(nome, a.particao, dir_saida, a.refazer)
    # agrega tudo que estiver em cache (permite rodar por partes)
    for nome in ORDEM:
        f = dir_saida / "cache" / f"{nome}.csv"
        if nome not in prev and f.exists():
            prev[nome] = pd.read_csv(f)

    pd.concat([prev[n] for n in prev_ordem(prev)]).to_csv(dir_saida / f"previsoes_{a.particao}.csv", index=False)
    met, resumo = metricas(prev)
    met.to_csv(dir_saida / "metricas_por_classe.csv", index=False)
    tab = tabela_comparativa(resumo, a.particao)
    tab.to_csv(dir_saida / "tabela_comparativa.csv", index=False)
    print(tab.to_string(index=False))
    paineis_matrizes(prev, dir_saida, a.particao)
    if len(prev) == len(ORDEM):
        erros_melhor_modelo(prev, dir_saida, a.particao)
        if a.particao == "teste":   # cópia na posição sugerida pelo enunciado
            pd.concat([prev[n] for n in ORDEM]).to_csv(C.DIR_RESULTADOS / "previsoes_teste.csv", index=False)
    print("Saídas em", dir_saida)


if __name__ == "__main__":
    main()
