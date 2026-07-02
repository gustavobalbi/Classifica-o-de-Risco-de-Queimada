"""
11_baixar_risco_inpe.py
Baixa o indice OFICIAL de Risco de Fogo do INPE (Programa Queimadas,
FireRiskModel 2.2, NetCDF diario) e amostra o valor na coordenada de cada
evento de foco real (gerado pelo 08_baixar_firms.py). Isso substitui a
heuristica de tercis usada antes por um rotulo de verdade, publicado por
uma fonte oficial.

Metodologia do indice (INPE, "Risco de Fogo: Metodologia do Calculo"):
  Escala continua de 0 a 1, classificada em 5 categorias:
  Minimo (<0.15), Baixo, Medio, Alto, Critico (~1.0).
  Aqui mapeamos as 5 categorias oficiais para as 3 usadas no resto do
  pipeline: Minimo+Baixo -> baixo(0), Medio -> medio(1), Alto+Critico -> alto(2).

IMPORTANTE - nao testado ao vivo (nao consigo baixar/abrir .nc do INPE
daqui pra confirmar o nome exato das variaveis dentro do arquivo). O script
tenta nomes comuns de variavel/coordenada e imprime o que encontrar no
primeiro arquivo baixado - se nao bater, me manda esse print que eu ajusto.

Fonte: https://dataserver-coids.inpe.br/queimadas/queimadas/riscofogo_meteorologia/observado/risco_fogo/
Cobertura confirmada: 01/01/2026 a 02/06/2026 (por isso o projeto usa esse
recorte - "primeiro semestre de 2026" - em vez de ate a data de hoje).

Roda: python 11_baixar_risco_inpe.py   (depois de 08_baixar_firms.py)
Saida: ../saida/real_risco_inpe.csv
"""
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

DATA_INICIO = date(2026, 1, 1)
DATA_FIM = date(2026, 6, 2)

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "saida"
CACHE_NC = RAIZ / "data" / "cache_risco_inpe"
CACHE_NC.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://dataserver-coids.inpe.br/queimadas/queimadas/riscofogo_meteorologia/observado/risco_fogo"

# nomes candidatos - o script tenta cada um, na ordem, e avisa qual usou
CANDIDATOS_VARIAVEL = ["Risco_Fogo", "RiscoFogo", "FireRisk", "risco_fogo", "fire_risk", "RF", "band_data"]
CANDIDATOS_LAT = ["latitude", "lat", "y"]
CANDIDATOS_LON = ["longitude", "lon", "x"]


def baixar_nc(dia: date) -> Path | None:
    nome = f"INPE_FireRiskModel_2.2_FireRisk_{dia.strftime('%Y%m%d')}.nc"
    destino = CACHE_NC / nome
    if destino.exists():
        return destino
    url = f"{BASE_URL}/{nome}"
    resp = requests.get(url, timeout=120)
    if resp.status_code != 200:
        return None
    destino.write_bytes(resp.content)
    return destino


def identificar_nomes(ds: xr.Dataset):
    var = next((v for v in CANDIDATOS_VARIAVEL if v in ds.data_vars), None)
    if var is None:
        # pega a primeira variavel com 2 dimensoes (assume que e a variavel espacial)
        var = next((v for v in ds.data_vars if ds[v].ndim >= 2), list(ds.data_vars)[0])
    lat_nome = next((c for c in CANDIDATOS_LAT if c in ds.coords or c in ds.dims), None)
    lon_nome = next((c for c in CANDIDATOS_LON if c in ds.coords or c in ds.dims), None)
    return var, lat_nome, lon_nome


def categoria_3_classes(valor: float) -> int:
    """Mapeia a escala continua 0-1 do INPE para baixo(0)/medio(1)/alto(2)."""
    if valor < 0.4:
        return 0
    if valor < 0.7:
        return 1
    return 2


# ---------------------------------------------------------------------------
eventos = pd.read_csv(SAIDA / "real_firms_eventos.csv", parse_dates=["data"])
datas_necessarias = sorted(eventos["data"].dt.date.unique())
print(f"Precisamos de risco INPE para {len(datas_necessarias)} datas distintas.")

nomes_identificados = None
resultados = []
primeiro_evento = True
faltantes = []

for dia in datas_necessarias:
    if dia < DATA_INICIO or dia > DATA_FIM:
        continue
    caminho = baixar_nc(dia)
    if caminho is None:
        faltantes.append(dia)
        continue
    try:
        ds = xr.open_dataset(caminho)
        if nomes_identificados is None:
            var, lat_nome, lon_nome = identificar_nomes(ds)
            nomes_identificados = (var, lat_nome, lon_nome)
            print(f"Variaveis do NetCDF: {list(ds.data_vars)}")
            print(f"Coordenadas: {list(ds.coords)}")
            print(f"Usando variavel='{var}', lat='{lat_nome}', lon='{lon_nome}'\n")
        var, lat_nome, lon_nome = nomes_identificados

        eventos_do_dia = eventos[eventos["data"].dt.date == dia]
        fatia = ds[var]
        if "time" in fatia.dims:
            fatia = fatia.isel(time=0)  # arquivo diario -> so tem 1 passo de tempo
        if primeiro_evento:
            print(f"Dimensoes da variavel '{var}' apos reduzir tempo: {fatia.dims} {fatia.shape}")

        for _, ev in eventos_do_dia.iterrows():
            try:
                valor = float(
                    fatia.sel({lat_nome: ev["latitude"], lon_nome: ev["longitude"]}, method="nearest").values
                )
                if np.isnan(valor):
                    continue
                resultados.append({
                    "data": dia.isoformat(),
                    "latitude": ev["latitude"],
                    "longitude": ev["longitude"],
                    "risco_fogo_valor": round(valor, 4),
                    "label_risco_queimada": categoria_3_classes(valor),
                })
            except Exception as e:
                if primeiro_evento:
                    import traceback
                    print(f"\nERRO ao amostrar o primeiro evento (mostrando so uma vez):")
                    traceback.print_exc()
                    print()
            primeiro_evento = False
        ds.close()
    except Exception as e:
        print(f"  {dia}: erro ao processar NetCDF -> {e}")
        faltantes.append(dia)
    time.sleep(0.3)

if faltantes:
    print(f"\n{len(faltantes)} datas sem arquivo/risco dispon\u00edvel (gap do INPE ou erro): {faltantes[:10]}{'...' if len(faltantes) > 10 else ''}")

if not resultados:
    raise SystemExit(
        "Nenhum risco foi extraido. Provavelmente os nomes de variavel/coordenada "
        "nao bateram com os candidatos testados - roda de novo e me manda o print "
        "de 'Variaveis do NetCDF' e 'Coordenadas' que apareceu (se apareceu)."
    )

risco = pd.DataFrame(resultados)
risco.to_csv(SAIDA / "real_risco_inpe.csv", index=False)
print(f"\n{len(risco)} eventos com risco oficial do INPE -> {SAIDA / 'real_risco_inpe.csv'}")
print(risco["label_risco_queimada"].value_counts())
