"""
08_baixar_firms.py
Baixa focos de calor reais (NASA FIRMS, sensor VIIRS) para os 9 estados da
Amazonia Legal em 2026, e agrupa em "eventos" (celulas espaco-temporais)
no mesmo espirito do dataset sintetico: cada linha final tem n_focos e
frp_total agregados, nao um hotspot individual.

Precisa da variavel de ambiente FIRMS_MAP_KEY.
Se der erro HTTP, o mais provavel e a MAP_KEY invalida/expirada ou o SOURCE
sem cobertura para a data (ver comentario sobre NRT vs SP mais abaixo).

Como conseguir a MAP_KEY (gratis): https://firms.modaps.eosdis.nasa.gov/api/map_key/

Roda: python 08_baixar_firms.py
Saida: ../saida/real_firms_eventos.csv
"""
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from shapely.geometry import Point, shape

# ---------------------------------------------------------------------------
# CONFIGURACAO - ajuste aqui
# ---------------------------------------------------------------------------
MAP_KEY = os.environ.get("FIRMS_MAP_KEY")
if not MAP_KEY:
    raise SystemExit("Defina a variavel de ambiente FIRMS_MAP_KEY (ver README).")
DATA_INICIO = date(2026, 1, 1)
# escopo do projeto = 1o semestre de 2026, alinhado com a cobertura real do
# indice oficial de risco de fogo do INPE (ver 11_baixar_risco_inpe.py),
# que so tem dados publicados ate 02/06/2026
DATA_FIM = date(2026, 6, 2)

# A FIRMS so mantem o "NRT" (near real-time) disponivel por uma janela curta
# (checamos isso na pratica: cobre so os ultimos ~2 meses). Para datas mais
# antigas dentro do periodo pedido, usamos o "SP" (Standard Processing,
# qualidade cientifica, com alguns meses de atraso). O script consulta a
# disponibilidade real das duas fontes antes de baixar, em vez de assumir.
SOURCE = "VIIRS_SNPP_NRT"
SOURCE_ANTIGO = "VIIRS_SNPP_SP"

CELULA_GRAU = 0.5  # tamanho da celula espaco-temporal para agrupar hotspots em "eventos"

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "saida"
SAIDA.mkdir(parents=True, exist_ok=True)

geo = json.loads((RAIZ / "data" / "brasil_amazonia_legal.geojson").read_text(encoding="utf-8"))
poligonos = {f["properties"]["sigla"]: shape(f["geometry"]).buffer(0) for f in geo["features"]}

# aproximacao grosseira de bioma predominante por UF (nao ha shapefile de
# biomas neste projeto ainda - para bioma exato, integrar depois o shapefile
# de biomas do IBGE)
BIOMA_POR_UF = {
    "AC": "Amazonia", "AM": "Amazonia", "AP": "Amazonia", "PA": "Amazonia",
    "RO": "Amazonia", "RR": "Amazonia",
    "MT": "Cerrado", "TO": "Cerrado", "MA": "Cerrado",
}

BBOX = "-73.99,-18.04,-41.8,5.27"  # west,south,east,north (Amazonia Legal)


def janelas_de_5_dias(inicio: date, fim: date):
    """A Area API da FIRMS aceita no maximo 5 dias por chamada (confirmado
    via erro "Invalid day range. Expects [1..5]")."""
    atual = inicio
    while atual <= fim:
        janela_fim = min(atual + timedelta(days=4), fim)
        yield atual, janela_fim
        atual = janela_fim + timedelta(days=1)


def obter_intervalo_disponivel(source: str):
    url = f"https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{MAP_KEY}/{source}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    from io import StringIO
    df_disp = pd.read_csv(StringIO(resp.text))
    linha = df_disp.iloc[0]
    return date.fromisoformat(linha["min_date"]), date.fromisoformat(linha["max_date"])


print("Consultando disponibilidade de dados...")
disponibilidade = {}
for src in (SOURCE, SOURCE_ANTIGO):
    try:
        ini_disp, fim_disp = obter_intervalo_disponivel(src)
        disponibilidade[src] = (ini_disp, fim_disp)
        print(f"  {src}: {ini_disp} -> {fim_disp}")
    except Exception as e:
        print(f"  {src}: nao consegui checar ({e})")
print()


def escolher_fonte(dia: date):
    """Usa NRT se o dia estiver dentro do intervalo disponivel dele; senao
    cai para SP (processamento padrao, mais lento mas cobre datas antigas)."""
    for src in (SOURCE, SOURCE_ANTIGO):
        if src in disponibilidade:
            ini_disp, fim_disp = disponibilidade[src]
            if ini_disp <= dia <= fim_disp:
                return src
    return SOURCE  # fallback se a checagem de disponibilidade falhou


def baixar_janela(data_fim_janela: date, n_dias: int, source: str) -> pd.DataFrame:
    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{MAP_KEY}/{source}/{BBOX}/{n_dias}/{data_fim_janela.isoformat()}"
    )
    resp = requests.get(url, timeout=60)
    if resp.status_code != 200:
        # a FIRMS costuma explicar o motivo no corpo da resposta - mostramos
        # isso em vez de so "400 Bad Request" generico
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    if not resp.text or resp.text.startswith("Invalid"):
        raise RuntimeError(f"Resposta invalida da FIRMS: {resp.text[:300]}")
    from io import StringIO
    return pd.read_csv(StringIO(resp.text))


print(f"Baixando focos FIRMS de {DATA_INICIO} a {DATA_FIM}...")
partes = []
for ini, fim in janelas_de_5_dias(DATA_INICIO, DATA_FIM):
    n_dias = (fim - ini).days + 1
    # a fonte pode mudar no meio de uma janela de 5 dias (ex. transicao SP -> NRT);
    # nesse caso usamos a fonte do ultimo dia da janela, que cobre a maior parte
    source = escolher_fonte(fim)
    try:
        df_janela = baixar_janela(fim, n_dias, source)
        print(f"  {ini} -> {fim} ({source}): {len(df_janela)} hotspots")
        partes.append(df_janela)
    except Exception as e:
        print(f"  {ini} -> {fim} ({source}): ERRO -> {e}")
    time.sleep(1)  # gentileza com a API

if not partes:
    raise SystemExit("Nenhum dado baixado - confira a MAP_KEY e a conexao.")

focos = pd.concat(partes, ignore_index=True).drop_duplicates()
print(f"\nTotal de hotspots brutos: {len(focos)}")

# ---------------------------------------------------------------------------
# filtra para dentro dos 9 estados (descarta o que caiu no bbox mas fora do
# territorio, ex. oceano ou paises vizinhos) e atribui UF real
# ---------------------------------------------------------------------------
def uf_do_ponto(lat, lon):
    p = Point(lon, lat)
    for sigla, poly in poligonos.items():
        if poly.contains(p):
            return sigla
    return None


focos["uf"] = [uf_do_ponto(la, lo) for la, lo in zip(focos["latitude"], focos["longitude"])]
focos = focos.dropna(subset=["uf"]).copy()
focos["bioma"] = focos["uf"].map(BIOMA_POR_UF)
print(f"Hotspots dentro dos 9 estados: {len(focos)}")

# ---------------------------------------------------------------------------
# agrupa hotspots em "eventos" por dia + celula espacial de 0.5 grau,
# no mesmo espirito de granularidade do dataset sintetico (n_focos, frp_total)
# ---------------------------------------------------------------------------
focos["lat_cel"] = (focos["latitude"] // CELULA_GRAU) * CELULA_GRAU
focos["lon_cel"] = (focos["longitude"] // CELULA_GRAU) * CELULA_GRAU

eventos = (
    focos.groupby(["acq_date", "lat_cel", "lon_cel", "uf", "bioma"])
    .agg(
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
        n_focos=("frp", "size"),
        frp_total=("frp", "sum"),
    )
    .reset_index()
    .rename(columns={"acq_date": "data"})
)
eventos = eventos.drop(columns=["lat_cel", "lon_cel"])

eventos.to_csv(SAIDA / "real_firms_eventos.csv", index=False)
print(f"\n{len(eventos)} eventos salvos em: {SAIDA / 'real_firms_eventos.csv'}")
