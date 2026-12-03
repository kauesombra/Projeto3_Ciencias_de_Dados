"""Painéis de curvas de aprendizagem dos seis treinos (usa só os históricos; não usa o teste).

Uso: python -m src.paineis_curvas
Gera resultados/figuras/painel_curvas_perda.png e painel_curvas_acuracia.png,
com o checkpoint (época do melhor F1 macro de validação) marcado em cada modelo.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C

ORDEM = list(C.EXPERIMENTOS)


def main():
    exp = pd.read_csv(C.ARQ_EXPERIMENTOS).set_index("nome")
    for tr, va, nome_arq, titulo in (("loss", "val_loss", "painel_curvas_perda", "Perda"),
                                     ("accuracy", "val_accuracy", "painel_curvas_acuracia", "Acurácia")):
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        for ax, nome in zip(axs.ravel(), ORDEM):
            h = pd.read_csv(C.DIR_HISTORICOS / f"{nome}.csv")
            ax.plot(h["epoca"], h[tr], label="treino"); ax.plot(h["epoca"], h[va], label="validação")
            ck = int(exp.loc[nome, "epoca_checkpoint"])
            ax.axvline(ck, ls="--", c="gray", lw=1, label=f"checkpoint (época {ck})")
            ax.set_title(f"{nome} - {titulo}", fontsize=11); ax.set_xlabel("Época"); ax.legend(fontsize=8)
        fig.text(0.01, 0.005, "Fonte: NWPU-RESISC45 (Cheng et al., 2017); elaboração própria.", fontsize=8)
        plt.tight_layout(); plt.savefig(C.DIR_FIGURAS / f"{nome_arq}.png", dpi=130); plt.close()
    print("Painéis salvos em", C.DIR_FIGURAS)


if __name__ == "__main__":
    main()
