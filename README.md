# Projeto 3 – Classificação de Cenas Aéreas com Redes Neurais (NWPU-RESISC45)

Disciplina de Ciência de Dados – Unidade III (Redes neurais e Deep Learning).
**Equipe:** Kauê Sombra e Derek · **Repositório:** https://github.com/kauesombra/Projeto3_Ciencias_de_Dados

Compara duas MLPs, duas CNNs (128×128) e o efeito da resolução (CNNs em 256×256) em
10 classes do NWPU-RESISC45, com pesos novos (sem pré-treinamento).

## Classes (ordem fixa em todo o projeto)
`airport, beach, circular_farmland, dense_residential, desert, forest, harbor, mountain, river, storage_tank`

## Versões
Python 3.12 · TensorFlow/Keras (ver `requirements.txt` e `resultados/historicos/*_config.json`, que
registram as versões exatas usadas em cada treino).

## Instalação
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
GPU: TensorFlow ≥ 2.11 **não** usa GPU no Windows nativo. Use WSL2 (`pip install "tensorflow[and-cuda]"`)
ou o Google Colab. Em CPU os treinos funcionam, mas as CNNs em 256×256 são lentas.

## Dados
Baixe o NWPU-RESISC45 (links na Seção 7 do enunciado) e coloque **somente as 10 pastas** em
`dados/raw/NWPU-RESISC45/<classe>/`. Se você extraiu o dataset completo:
```bash
python -m src.filtrar_classes "/caminho/para/NWPU-RESISC45"
```
Os originais não são alterados nem versionados no Git.

## Ordem de execução
| # | Comando / notebook | O que faz |
|---|---|---|
| 1 | `python -m src.data_prep` | Inventário, duplicatas, partição 70/15/15 (semente 42), estatísticas só do treino |
| 2 | `python -m src.exploracao` | Figuras da análise exploratória (só treino) |
| 3 | `python -m src.train --nome MLP-A-128` (e os outros 5) | Treina e salva o melhor checkpoint por F1 macro de validação |
| 4 | `python -m src.relatorio_validacao --nome <NOME>` | Curvas, matriz de confusão e métricas **de validação** de um modelo |
| 5 | `python -m src.paineis_curvas` | Painéis de curvas dos seis treinos |
| 6 | `python -m src.avaliar --particao validacao` | Recalcula as métricas dos seis modelos salvos na validação (sem retreinar) |
| 7 | `python -m src.avaliar --particao teste --confirmo-avaliacao-final` | **Avaliação final no teste, uma única vez**, depois de fechar todas as escolhas |
| 8 | `python -m src.comparacoes` | Comparações pareadas e intervalos de confiança no teste (usa só as previsões salvas) |

Nomes dos seis treinos: `MLP-A-128, MLP-B-128, CNN-A-128, CNN-B-128, CNN-A-256, CNN-B-256`.
Os notebooks em `notebooks/` executam as mesmas etapas com comentários.

> Teste de fumaça (não é treino final, não grava em `experimentos.csv`):
> `python -m src.train --nome CNN-A-256 --max-epocas 2 --fumaca`

## Resultados de validação dos seis treinos (uma execução por modelo)
| Treino | Parâmetros | F1 macro (val.) | Acurácia (val.) | Épocas / checkpoint | Tempo total (s) |
|---|---|---|---|---|---|
| MLP-A-128 | 12.585.738 | 0,508 | 0,548 | 21 / 13 | 74,6 |
| MLP-B-128 | 25.331.850 | 0,409 | 0,442 | 40 / 33 | 203,1 |
| CNN-A-128 | 95.210 | 0,879 | 0,880 | 40 / 40 | 289,4 |
| CNN-B-128 | 1.177.706 | 0,881 | 0,880 | 30 / 22 | 502,4 |
| CNN-A-256 | 95.210 | 0,868 | 0,869 | 40 / 40 | 1.043,5 |
| CNN-B-256 | 1.177.706 | 0,877 | 0,877 | 33 / 25 | 2.159,3 |

Detalhes por época em `resultados/historicos/`, métricas por classe em `resultados/metricas_val_*.csv` e
`resultados/avaliacao_validacao/`, e figuras em `resultados/figuras/`.

## Resultados no teste (avaliação única, 1.050 imagens, após fechar todas as escolhas)
| Treino | F1 macro (teste) | IC 95% (bootstrap) | Acurácia (teste) | Tempo mediano/época (s) |
|---|---|---|---|---|
| MLP-A-128 | 0,463 | 0,435 – 0,487 | 0,509 | 2,1 |
| MLP-B-128 | 0,398 | 0,370 – 0,424 | 0,426 | 3,7 |
| CNN-A-128 | 0,870 | 0,849 – 0,888 | 0,871 | 6,4 |
| CNN-B-128 | 0,888 | 0,869 – 0,906 | 0,889 | 15,4 |
| CNN-A-256 | 0,855 | 0,833 – 0,874 | 0,856 | 24,7 |
| CNN-B-256 | 0,893 | 0,873 – 0,911 | 0,893 | 60,1 |

Arquivos em `resultados/avaliacao_teste/` (previsões, métricas por classe, matrizes, erros, comparações pareadas)
e `resultados/previsoes_teste.csv`. Comparações pareadas: `python -m src.comparacoes` (McNemar e bootstrap;
são 7 comparações sem correção para múltiplos testes e cada modelo foi treinado uma única vez).
Hardware dos treinos: NVIDIA Tesla T4 (Google Colab).

## Modelos salvos
Os checkpoints (`modelos/<NOME>.keras`) não vão ao Git: MLP-A (151 MB) e MLP-B (304 MB) excedem o limite de 100 MB
do GitHub. Download: https://drive.google.com/drive/folders/1trhXGaPElzxl8y1ChhuUXrGIgaG_xsOJ (pasta com os seis arquivos `.keras`). Depois de baixar, coloque os seis arquivos em
`modelos/` e rode o passo 6 ou 7 acima para avaliar sem treinar novamente.

## Protocolo (resumo)
- Partição estratificada 70/15/15, semente 42, caminhos ordenados antes do sorteio; imagens duplicadas
  ou quase idênticas ficam sempre na mesma partição (`dados/splits/particoes.csv`).
- Entrada RGB redimensionada **a partir do original 256×256**; pixels/255 e padronização por canal
  com média/desvio calculados **somente no treino** (`dados/splits/estatisticas_treino.json`).
- Aumento de dados (flips e rotação) apenas no treino.
- Mesmos hiperparâmetros nos seis treinos (ver `src/config.py`); seleção de configuração e checkpoint
  pelo **F1 macro da validação**. O teste só é usado na avaliação final dos seis modelos.

## Estrutura
```
src/        config, data_prep, exploracao, datasets, models, train, relatorio_validacao
notebooks/  exploração e preparação; treino e validação
dados/      raw/ (originais, fora do Git) · splits/ (particoes.csv, inventario.csv, estatísticas)
modelos/    checkpoints (.keras)  ·  resultados/  experimentos.csv, históricos, figuras
docs/       acompanhamento.pdf, artigo.pdf, pitch.pdf
```
