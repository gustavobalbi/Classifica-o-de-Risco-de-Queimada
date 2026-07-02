"""
10_montar_dataset_real.py
Junta os focos reais (08), o clima real (09) e o desmatamento real (09,
se disponivel) num dataset com o MESMO esquema de colunas do dataset
sintetico, para que 01_eda.py em diante rodem sem nenhuma mudanca.

Aproximacoes assumidas (documentadas aqui de proposito):
  - uso_solo: NAO temos uma classificacao de uso do solo por ponto ainda
    (isso viria do MapBiomas, land cover raster) -> fica "Nao_classificado".
    Incremento futuro: cruzar cada ponto com o raster do MapBiomas Collection 8.
  - area_queimada_ha: FIRMS da hotspots (pontos), nao area queimada (isso
    seria o produto MODIS MCD64A1, "burned area"). Aqui uso uma aproximacao
    heuristica a partir de n_focos e frp_total. Incremento futuro: trocar
    por MCD64A1 de verdade.
  - label_risco_queimada: usa o indice OFICIAL de Risco de Fogo do INPE
    (11_baixar_risco_inpe.py), amostrado na coordenada de cada evento.
    Fallback (so se 11 nao rodou): 3 classes por tercil a partir de um
    indice combinando frp_total e dias_sem_chuva - nesse caso, deixar claro
    no relatorio/TCC que e uma escolha de modelagem, nao um rotulo oficial.
  - area_desmatada_km2: se o DETER (script 09) nao respondeu, cai para 0
    esse mes/UF nao tem alerta registrado (nao confundir com "sem desmatamento").

Roda: python 10_montar_dataset_real.py   (depois de 08 e 09)
Saida: ../saida/dataset_corrigido.csv   (mesmo nome do 00_corrigir_geografia.py -
       os scripts 01 a 07 continuam funcionando sem alteracao nenhuma)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "saida"

eventos = pd.read_csv(SAIDA / "real_firms_eventos.csv", parse_dates=["data"])
clima = pd.read_csv(SAIDA / "real_clima_diario.csv", parse_dates=["data"])

df = eventos.merge(clima, on=["uf", "data"], how="left")

antes = len(df)
df = df.dropna(subset=["temperatura_max_c", "precipitacao_mm", "umidade_pct", "vento_kmh"])
print(f"Eventos sem clima correspondente (descartados): {antes - len(df)}")

# ---------------------------------------------------------------------------
# rotulo de risco: usa o indice OFICIAL do INPE (11_baixar_risco_inpe.py) se
# disponivel; cai para a heuristica de tercis so como ultimo recurso
# ---------------------------------------------------------------------------
caminho_risco_inpe = SAIDA / "real_risco_inpe.csv"
if caminho_risco_inpe.exists():
    risco_inpe = pd.read_csv(caminho_risco_inpe, parse_dates=["data"])
    risco_inpe = risco_inpe.rename(columns={"latitude": "lat_evento", "longitude": "lon_evento"})
    df = df.merge(
        risco_inpe[["data", "lat_evento", "lon_evento", "label_risco_queimada"]],
        left_on=["data", "latitude", "longitude"],
        right_on=["data", "lat_evento", "lon_evento"],
        how="left",
    ).drop(columns=["lat_evento", "lon_evento"])
    antes_label = len(df)
    df = df.dropna(subset=["label_risco_queimada"])
    df["label_risco_queimada"] = df["label_risco_queimada"].astype(int)
    print(f"Eventos com r\u00f3tulo oficial INPE: {len(df)} (descartados {antes_label - len(df)} sem correspond\u00eancia)")
    ROTULO_OFICIAL = True
else:
    print("real_risco_inpe.csv n\u00e3o encontrado -> rode 11_baixar_risco_inpe.py antes. "
          "Usando heur\u00edstica de tercis como fallback (menos rigoroso).")
    ROTULO_OFICIAL = False

# ---------------------------------------------------------------------------
# desmatamento (se o DETER respondeu no script 09)
# ---------------------------------------------------------------------------
caminho_deter = SAIDA / "real_desmatamento_mensal.csv"
if caminho_deter.exists():
    deter = pd.read_csv(caminho_deter)
    df["mes"] = df["data"].dt.to_period("M").astype(str)
    df = df.merge(deter, on=["uf", "mes"], how="left")
    df["area_desmatada_km2"] = df["area_desmatada_km2_mes"].fillna(0)
    df = df.drop(columns=["mes", "area_desmatada_km2_mes"])
    print("Desmatamento real (DETER) incorporado.")
else:
    df["area_desmatada_km2"] = 0.0
    print("DETER indisponivel -> area_desmatada_km2 = 0 para todos os registros (ver docstring).")

# ---------------------------------------------------------------------------
# colunas aproximadas (ver docstring do topo do arquivo)
# ---------------------------------------------------------------------------
df["uso_solo"] = "Nao_classificado"

# heuristica de area queimada: quanto mais focos e mais intensos (FRP), maior
# a area estimada - constante calibrada apenas para ficar em ordem de
# grandeza parecida com o dataset sintetico (nao e um produto cientifico)
df["area_queimada_ha"] = (df["n_focos"] * (df["frp_total"] / df["n_focos"].clip(lower=1)) * 2.2).round(2)

if not ROTULO_OFICIAL:
    # fallback: indice de risco (heuristica) -> 3 classes por tercil, usado
    # somente se o 11_baixar_risco_inpe.py nao tiver rodado / nao ter dados
    indice_risco = (
        (df["frp_total"] / df["frp_total"].max())
        + (df["dias_sem_chuva"] / df["dias_sem_chuva"].max().clip(1))
    )
    df["label_risco_queimada"] = pd.qcut(indice_risco, 3, labels=[0, 1, 2]).astype(int)

# ---------------------------------------------------------------------------
# esquema final identico ao dataset_corrigido.csv gerado por
# 00_corrigir_geografia.py, para o resto do pipeline (01 a 07) nao mudar nada
# ---------------------------------------------------------------------------
df["uf_dataset_original"] = df["uf"]  # aqui a UF ja e a real (nao ha "original sintetica")
df["data"] = df["data"].dt.strftime("%Y-%m-%d")

colunas_finais = [
    "data", "bioma", "uf_dataset_original", "latitude", "longitude",
    "temperatura_max_c", "precipitacao_mm", "umidade_pct", "vento_kmh",
    "dias_sem_chuva", "area_desmatada_km2", "uso_solo", "area_queimada_ha",
    "n_focos", "frp_total", "label_risco_queimada", "uf",
]
df = df[colunas_finais]

df.to_csv(SAIDA / "dataset_corrigido.csv", index=False)
print(f"\nDataset real montado: {len(df)} registros -> {SAIDA / 'dataset_corrigido.csv'}")
print("Agora roda 01_eda.py em diante normalmente - eles vao usar esse dataset real.")
print(df["label_risco_queimada"].value_counts())

# metadado lido pelo 07_generate_report.py para decidir se mostra o aviso de
# "rotulo heuristico" (so quando o fallback de tercis foi realmente usado)
import json
with open(SAIDA / "rotulo_fonte.json", "w", encoding="utf-8") as f:
    json.dump({"fonte": "INPE_oficial" if ROTULO_OFICIAL else "heuristica_tercis"}, f)
