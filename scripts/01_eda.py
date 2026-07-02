"""
01_eda.py
Analise exploratoria do dataset de queimadas (com UF corrigida geograficamente).
Roda: python 01_eda.py  (depois de 00_corrigir_geografia.py)
Entrada:  ../saida/dataset_corrigido.csv
Saida:    ../saida/eda/*.csv (resumos usados no relatorio final)
"""
import pandas as pd
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "saida" / "dataset_corrigido.csv"
SAIDA = RAIZ / "saida" / "eda"
SAIDA.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ENTRADA)
df["data"] = pd.to_datetime(df["data"])

print(f"Registros: {len(df)} | Colunas: {list(df.columns)}")
print(f"Periodo: {df['data'].min().date()} -> {df['data'].max().date()}")
print("\nDistribuicao do risco (0=baixo,1=medio,2=alto):")
print(df["label_risco_queimada"].value_counts().sort_index())

# 1. Resumo nulos / tipos
resumo_tipos = pd.DataFrame({
    "coluna": df.columns,
    "tipo": df.dtypes.astype(str).values,
    "nulos": df.isnull().sum().values,
})
resumo_tipos.to_csv(SAIDA / "resumo_colunas.csv", index=False)

# 2. Estatisticas por UF (usadas depois no mapa)
por_uf = df.groupby("uf").agg(
    n_registros=("uf", "size"),
    n_focos_total=("n_focos", "sum"),
    area_queimada_ha_total=("area_queimada_ha", "sum"),
    area_desmatada_km2_media=("area_desmatada_km2", "mean"),
    risco_medio=("label_risco_queimada", "mean"),
    pct_risco_alto=("label_risco_queimada", lambda s: (s == 2).mean() * 100),
    temp_max_media=("temperatura_max_c", "mean"),
    dias_sem_chuva_media=("dias_sem_chuva", "mean"),
).round(2).reset_index()
por_uf.to_csv(SAIDA / "estatisticas_por_uf.csv", index=False)
print("\nEstatisticas por UF:")
print(por_uf)

# 3. Estatisticas por bioma
por_bioma = df.groupby("bioma").agg(
    n_registros=("bioma", "size"),
    risco_medio=("label_risco_queimada", "mean"),
    area_queimada_ha_media=("area_queimada_ha", "mean"),
).round(2).reset_index()
por_bioma.to_csv(SAIDA / "estatisticas_por_bioma.csv", index=False)

# 4. Serie temporal mensal (para dar contexto e ja preparar terreno p/ etapa 2 do projeto - RNN)
serie_mensal = (
    df.set_index("data")
    .resample("MS")
    .agg(n_focos=("n_focos", "sum"), area_queimada_ha=("area_queimada_ha", "sum"), risco_medio=("label_risco_queimada", "mean"))
    .round(2)
    .reset_index()
)
serie_mensal.to_csv(SAIDA / "serie_mensal.csv", index=False)

# 5. Correlacao entre variaveis numericas
num_cols = df.select_dtypes(include="number").columns
corr = df[num_cols].corr().round(2)
corr.to_csv(SAIDA / "matriz_correlacao.csv")

print(f"\nArquivos de EDA salvos em: {SAIDA}")
