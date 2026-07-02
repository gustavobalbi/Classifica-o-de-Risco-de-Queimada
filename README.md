# Projeto IC — Classificação de Risco de Queimada (Etapa 1)

Pipeline completo, do dado bruto ao relatório interativo, referente à **Etapa 1** do
projeto de pesquisa (classificação supervisionada — ver `metadata_e_fontes.docx`).

## Estrutura

```
projeto/
├── data/
│   ├── dataset_queimadas_1000_registros.xlsx   # dataset original
│   └── brasil_amazonia_legal.geojson           # limites dos 9 estados da Amazônia Legal
├── scripts/
│   ├── 01_eda.py                 # análise exploratória
│   ├── 02_preprocessing.py       # limpeza + engenharia de atributos
│   ├── 03_train_model.py         # Random Forest (baseline)
│   ├── 05_train_mlp_sklearn.py   # MLP + grid de taxa de aprendizado/momentum/arquitetura
│   ├── 06_train_mlp_keras.py     # mesmo MLP em Keras/TensorFlow, com curvas de treino
│   └── 07_generate_report.py     # monta o relatório HTML interativo
├── saida/                     # tudo gerado pelos scripts (criado automaticamente)
└── requirements.txt
```

## Como rodar

```bash
cd projeto
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cd scripts
python 00_corrigir_geografia.py
python 01_eda.py
python 02_preprocessing.py
python 03_train_model.py
python 05_train_mlp_sklearn.py
python 06_train_mlp_keras.py
python 07_generate_report.py
```

Ao final, abra `saida/relatorio_queimadas.html` direto no navegador — não precisa de
servidor, todo o processamento roda no próprio HTML (o único requisito é internet
para carregar Leaflet/Chart.js/fontes via CDN na primeira vez).

## O que cada etapa faz

- **00_corrigir_geografia.py** — o dataset sintético tem `latitude`/`longitude` geradas
  de forma independente da coluna `uf`: **91% dos registros caem fora do estado
  rotulado**. Este script recalcula a UF real por point-in-polygon contra o GeoJSON
  (com fallback por distância pro estado mais próximo, para pontos fora dos 9
  polígonos). A partir daqui, mapa, EDA e modelo usam a UF geograficamente correta —
  a coluna original fica preservada como `uf_dataset_original` para auditoria.
- **01_eda.py** — estatísticas por UF/bioma, série mensal (n° de focos, área queimada,
  risco médio), matriz de correlação. Serve de base para o mapa e para a futura Etapa 2
  (predição de série temporal com RNN/LSTM).
- **02_preprocessing.py** — remove duplicatas, extrai `mes`/`ano`/`estacao` (seca vs.
  chuvosa) da data, faz one-hot encoding de `bioma`, `uf`, `uso_solo`, `estacao`.
- **03_train_model.py** — `RandomForestClassifier` (300 árvores, `class_weight="balanced"`
  por causa do desbalanceamento das classes), split 80/20 estratificado, salva modelo
  (`modelo_rf.joblib`), métricas (`metricas_modelo.json`) e importância de atributos.
  No dataset atual: **acurácia 91%, F1-macro 88.5%**.
- **05_train_mlp_sklearn.py** — perceptron multicamada (`MLPClassifier`), com um grid
  de 7 configurações variando solver (sgd/adam), taxa de aprendizado, momentum e
  arquitetura — exatamente o objetivo específico do projeto. Escolhe a melhor por
  F1-macro e salva modelo + scaler + o grid completo (`experimento_mlp.csv`).
  No dataset atual: **acurácia 93%, F1-macro 92.2%**.
- **06_train_mlp_keras.py** — a mesma tarefa em Keras/TensorFlow (64→32→16→3,
  SGD com momentum explícito), conforme a metodologia do projeto. Salva o histórico
  de treino/validação por época (`historico_treino_keras.json`) para as curvas de
  loss/acurácia no relatório. No dataset atual: **acurácia 93.5%, F1-macro 92.1%**.
- **07_generate_report.py** — junta tudo (GeoJSON + dados + métricas dos 3 modelos)
  em um único HTML com Leaflet (mapa com toggle coroplético/pontos), comparação de
  modelos, tabela do experimento de hiperparâmetros e curvas de treino do Keras.

## Experimentos que não funcionaram

Vale documentar tentativas que não deram certo — isso também é ciência.

**SMOTE para balancear a classe "médio" (13% dos dados reais)**: testamos
sobre-amostragem sintética (SMOTE) no conjunto de treino do Random Forest e do
MLP, aplicada só no treino (nunca no teste). Resultado:
- Random Forest: F1 da classe "médio" praticamente igual (0.37 → 0.36).
- MLP: piorou (F1-macro caiu de 0.618 para 0.605, acurácia de 75,7% para 68%).

**Hipótese**: a classe "médio" do índice do INPE (risco 0,4–0,7) provavelmente
se sobrepõe, no espaço de atributos, com "baixo" e "alto" vizinhos — ou seja,
há exemplos de risco médio com clima/focos parecidos demais com os das classes
adjacentes. O SMOTE interpola pontos sintéticos entre vizinhos reais da classe
minoritária; se essa classe já ocupa uma zona ambígua do espaço de atributos,
os pontos sintéticos caem nessa mesma zona confusa e não ensinam uma fronteira
de decisão nova — só adicionam ruído. Isso indica uma limitação do problema
(sobreposição real entre risco médio e as classes vizinhas), não da técnica.
Decisão: revertido, mantendo apenas `class_weight="balanced"` no Random Forest.

## Próximos passos sugeridos (Etapa 2 do projeto)

- Usar `saida/eda/serie_mensal.csv` como ponto de partida para uma RNN/LSTM de
  predição de série temporal (n° de focos ou área queimada por mês).
- Comparar desempenho da LSTM com uma CNN 1D simples, conforme a metodologia
  descrita no projeto (Lara-Benítez et al., 2021).
- Se quiser aumentar a base, dá para plugar dados reais do MapBiomas/PRODES/NASA
  FIRMS no lugar do dataset sintético atual, mantendo o mesmo pipeline.

## Dados reais (NASA FIRMS + Open-Meteo + INPE Risco de Fogo)

Scripts que baixam dados reais do **primeiro semestre de 2026** (01/01 a 02/06 —
recorte fixado pela cobertura real do índice oficial de risco do INPE) pra
substituir o dataset sintético, mantendo o mesmo esquema de colunas.

```bash
cd scripts
python 08_baixar_firms.py                    # focos de calor reais (precisa de MAP_KEY)
python 09_baixar_clima_e_desmatamento.py      # clima real + alertas de desmatamento
python 11_baixar_risco_inpe.py                # índice OFICIAL de risco de fogo do INPE
python 10_montar_dataset_real.py              # junta tudo em saida/dataset_corrigido.csv
python 01_eda.py                              # a partir daqui, roda tudo igual
python 02_preprocessing.py
python 03_train_model.py
python 05_train_mlp_sklearn.py
python 07_generate_report.py
```

**Atenção:** esses scripts (`08`, `09`, `10`, `11`) não foram testados rodando de
verdade — o ambiente onde eu os escrevi não tem acesso a essas APIs. Se der erro,
me manda a mensagem que eu ajusto. O `11` em especial tem risco maior de precisar
de ajuste: ele lê arquivos NetCDF do INPE e eu não consegui abrir um pra confirmar
o nome exato das variáveis internas — o script tenta nomes comuns e imprime o que
encontrar no terminal.

**Por que o rótulo de risco agora é diferente do que eu tinha proposto antes:**
Classificação supervisionada exige um rótulo verdadeiro (dado por uma fonte
externa), não um que o próprio modelo inventa. Nos dados reais não existe um
rótulo de risco pronto por evento — então, em vez de fabricar um com uma fórmula
circular (que usava as mesmas variáveis que alimentam o modelo), o `11` baixa o
**índice oficial de Risco de Fogo do INPE** (Programa Queimadas, escala 0–1,
5 categorias oficiais mapeadas para as 3 usadas aqui: baixo/médio/alto) e amostra
o valor na coordenada exata de cada foco. Isso é publicado diariamente em
`https://dataserver-coids.inpe.br/queimadas/queimadas/riscofogo_meteorologia/observado/risco_fogo/`,
mas só tem cobertura até 02/06/2026 — por isso o projeto ficou com esse recorte.

**Aproximações que ainda restam** (documentadas em detalhe no topo do
`10_montar_dataset_real.py`):
- `uso_solo`: fica `"Nao_classificado"` — não há cruzamento com MapBiomas ainda.
- `area_queimada_ha`: heurística a partir de `n_focos`/`frp_total`, não é o produto
  científico real de área queimada (MODIS MCD64A1).
- `area_desmatada_km2`: vem do DETER (TerraBrasilis) se a API responder; senão
  fica 0 (não confundir com "sem desmatamento" — é "sem alerta capturado").
