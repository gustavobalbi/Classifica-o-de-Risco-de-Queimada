"""
02_preprocessing.py
Limpeza e engenharia de atributos para o modelo de classificacao.
Roda: python 02_preprocessing.py  (depois de 00_corrigir_geografia.py)
Entrada:  ../saida/dataset_corrigido.csv
Saida:    ../saida/dataset_processado.csv
"""
import pandas as pd
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "saida" / "dataset_corrigido.csv"
SAIDA = RAIZ / "saida"
SAIDA.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ENTRADA)
df["data"] = pd.to_datetime(df["data"])

# --- checagens basicas de qualidade ---
assert df.isnull().sum().sum() == 0, "Existem valores nulos - tratar antes de seguir."
antes = len(df)
df = df.drop_duplicates()
print(f"Duplicatas removidas: {antes - len(df)}")

# --- engenharia de atributos temporais ---
df["mes"] = df["data"].dt.month
df["ano"] = df["data"].dt.year


def estacao(mes: int) -> str:
    # estacao seca amazonica ~ jun-nov (referencia usada nos estudos de queimada da regiao)
    return "seca" if mes in (6, 7, 8, 9, 10, 11) else "chuvosa"


df["estacao"] = df["mes"].apply(estacao)

# --- codificacao de categoricas (one-hot) ---
df_proc = pd.get_dummies(
    df,
    columns=["bioma", "uf", "uso_solo", "estacao"],
    prefix=["bioma", "uf", "uso", "estacao"],
)

# reordena para manter data/coordenadas legiveis no inicio (uteis para o relatorio/mapa)
colunas_id = ["data", "ano", "mes", "latitude", "longitude"]
colunas_id_originais = ["bioma", "uf", "uso_solo"]  # guarda versao legivel tambem
for c in colunas_id_originais:
    df_proc[f"{c}_original"] = df[c]

df_proc.to_csv(SAIDA / "dataset_processado.csv", index=False)
print(f"Dataset processado: {df_proc.shape[0]} linhas x {df_proc.shape[1]} colunas")
print(f"Salvo em: {SAIDA / 'dataset_processado.csv'}")
