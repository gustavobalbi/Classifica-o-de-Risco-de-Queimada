"""
09_baixar_clima_e_desmatamento.py
Baixa duas coisas, por estado (UF), para 2026:
 1) Clima diario real via Open-Meteo (ERA5) - sem chave, gratis.
 2) Alertas de desmatamento (DETER) via WFS do TerraBrasilis/INPE - sem chave,
    mas pode estar bloqueado dependendo da rede; se falhar, o script segue
    sem essa parte e o script 10 usa uma area_desmatada_km2 aproximada.

IMPORTANTE - nao testado ao vivo (minha sandbox nao acessa
api.open-meteo.com nem terrabrasilis.dpi.inpe.br).

Roda: python 09_baixar_clima_e_desmatamento.py  (depois de 08_baixar_firms.py)
Saida: ../saida/real_clima_diario.csv
       ../saida/real_desmatamento_mensal.csv  (se o DETER responder)
"""
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from shapely.geometry import shape

DATA_INICIO = "2026-01-01"
# escopo do projeto = 1o semestre de 2026 (ver 08_baixar_firms.py e
# 11_baixar_risco_inpe.py para o motivo dessa data fixa)
DATA_FIM = "2026-06-02"

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "saida"
SAIDA.mkdir(parents=True, exist_ok=True)

geo = json.loads((RAIZ / "data" / "brasil_amazonia_legal.geojson").read_text(encoding="utf-8"))
centroides = {
    f["properties"]["sigla"]: shape(f["geometry"]).buffer(0).centroid
    for f in geo["features"]
}

# ---------------------------------------------------------------------------
# 1) CLIMA - Open-Meteo Historical Weather API (ERA5), um estado = uma
#    chamada, cobrindo o periodo inteiro de uma vez
# ---------------------------------------------------------------------------
print("Baixando clima real (Open-Meteo)...")
clima_partes = []
for uf, centro in centroides.items():
    params = {
        "latitude": round(centro.y, 4),
        "longitude": round(centro.x, 4),
        "start_date": DATA_INICIO,
        "end_date": DATA_FIM,
        "daily": "temperature_2m_max,precipitation_sum,relative_humidity_2m_mean,wind_speed_10m_max",
        "timezone": "America/Sao_Paulo",
    }
    try:
        resp = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=60)
        resp.raise_for_status()
        d = resp.json()["daily"]
        df_uf = pd.DataFrame({
            "data": d["time"],
            "uf": uf,
            "temperatura_max_c": d["temperature_2m_max"],
            "precipitacao_mm": d["precipitation_sum"],
            "umidade_pct": d["relative_humidity_2m_mean"],
            "vento_kmh": d["wind_speed_10m_max"],
        })
        clima_partes.append(df_uf)
        print(f"  {uf}: {len(df_uf)} dias baixados")
    except Exception as e:
        print(f"  {uf}: ERRO -> {e}")
    time.sleep(0.5)

if not clima_partes:
    raise SystemExit("Nenhum dado de clima baixado - confira a conexao.")

clima = pd.concat(clima_partes, ignore_index=True)
clima["data"] = pd.to_datetime(clima["data"])
clima = clima.sort_values(["uf", "data"])

# dias_sem_chuva: contagem de dias consecutivos com chuva < 1mm, resetando
# a cada dia com chuva >= 1mm
def dias_consecutivos_sem_chuva(serie_precip):
    contador, resultado = 0, []
    for p in serie_precip:
        contador = 0 if p >= 1.0 else contador + 1
        resultado.append(contador)
    return resultado

clima["dias_sem_chuva"] = (
    clima.groupby("uf")["precipitacao_mm"]
    .transform(lambda s: pd.Series(dias_consecutivos_sem_chuva(s.tolist()), index=s.index))
)

clima.to_csv(SAIDA / "real_clima_diario.csv", index=False)
print(f"\nClima salvo em: {SAIDA / 'real_clima_diario.csv'} ({len(clima)} linhas)")

# ---------------------------------------------------------------------------
# 2) DESMATAMENTO - DETER via WFS do TerraBrasilis (best-effort)
# ---------------------------------------------------------------------------
print("\nBaixando alertas de desmatamento (DETER/TerraBrasilis)...")
url_wfs = "https://terrabrasilis.dpi.inpe.br/geoserver/deter-amz/wfs"
params_wfs = {
    "service": "WFS",
    "version": "2.0.0",
    "request": "GetFeature",
    "typeName": "deter-amz:deter_amz",
    "outputFormat": "application/json",
    "CQL_FILTER": f"VIEW_DATE BETWEEN '{DATA_INICIO}' AND '{DATA_FIM}'",
}
try:
    resp = requests.get(url_wfs, params=params_wfs, timeout=90)
    resp.raise_for_status()
    features = resp.json()["features"]
    linhas = []
    for f in features:
        p = f["properties"]
        linhas.append({
            "data": p.get("VIEW_DATE") or p.get("view_date"),
            "uf": p.get("UF") or p.get("uf"),
            "area_km2": p.get("AREAMUNKM") or p.get("areamunkm") or p.get("AREAUCKM") or 0,
            "classe": p.get("CLASSNAME") or p.get("classname"),
        })
    deter = pd.DataFrame(linhas)
    deter["data"] = pd.to_datetime(deter["data"], errors="coerce")
    deter["mes"] = deter["data"].dt.to_period("M").astype(str)
    desmatamento_mensal = (
        deter.groupby(["uf", "mes"])["area_km2"].sum().reset_index()
        .rename(columns={"area_km2": "area_desmatada_km2_mes"})
    )
    desmatamento_mensal.to_csv(SAIDA / "real_desmatamento_mensal.csv", index=False)
    print(f"DETER salvo: {len(deter)} alertas -> {SAIDA / 'real_desmatamento_mensal.csv'}")
except Exception as e:
    print(f"DETER indisponivel ({e}). O script 10 vai usar uma aproximacao no lugar disso.")
