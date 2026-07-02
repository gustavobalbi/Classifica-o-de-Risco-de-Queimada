"""
03_train_model.py
Treina um Random Forest para classificar label_risco_queimada (0=baixo,1=medio,2=alto),
conforme sugerido no projeto (Etapa 1 - classificacao supervisionada).
Roda: python 03_train_model.py
Entrada:  ../saida/dataset_processado.csv (gerado pelo 02_preprocessing.py)
Saida:    ../saida/modelo_rf.joblib
          ../saida/metricas_modelo.json
          ../saida/importancia_atributos.csv
          ../saida/predicoes_teste.csv   (usado no mapa do relatorio: acerto x erro por local)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "saida" / "dataset_processado.csv"
SAIDA = RAIZ / "saida"

df = pd.read_csv(ENTRADA, parse_dates=["data"])

ALVO = "label_risco_queimada"
# colunas que nao devem entrar como atributo (identificadores/vazamento de info textual)
EXCLUIR = [ALVO, "data", "bioma_original", "uf_original", "uso_solo_original", "uf_dataset_original"]
atributos = [c for c in df.columns if c not in EXCLUIR and pd.api.types.is_numeric_dtype(df[c])]
descartadas_texto = [c for c in df.columns if c not in EXCLUIR and not pd.api.types.is_numeric_dtype(df[c])]
if descartadas_texto:
    print(f"Colunas de texto descartadas automaticamente (nao numericas): {descartadas_texto}")

X = df[atributos]
y = df[ALVO]

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=0.2, random_state=42, stratify=y
)

# NOTA: testamos SMOTE (sobre-amostragem sintetica) aqui pra tentar melhorar
# a classe "medio" (minoritaria, so ~13% dos dados reais). Resultado: nao
# ajudou (F1 da classe medio ficou igual) - ver README, secao "Experimentos
# que nao funcionaram". Provavel causa: sobreposicao real entre as classes
# no espaco de atributos, nao um problema de quantidade de exemplos.
modelo = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
relatorio = classification_report(y_test, y_pred, target_names=["baixo", "medio", "alto"], output_dict=True)
matriz = confusion_matrix(y_test, y_pred).tolist()

print(f"Acuracia: {acc:.3f} | F1-macro: {f1_macro:.3f}")
print(classification_report(y_test, y_pred, target_names=["baixo", "medio", "alto"]))

metricas = {
    "acuracia": round(acc, 4),
    "f1_macro": round(f1_macro, 4),
    "classification_report": relatorio,
    "matriz_confusao": matriz,
    "classes": ["baixo", "medio", "alto"],
    "n_treino": len(X_train),
    "n_teste": len(X_test),
}
with open(SAIDA / "metricas_modelo.json", "w", encoding="utf-8") as f:
    json.dump(metricas, f, ensure_ascii=False, indent=2)

importancias = (
    pd.DataFrame({"atributo": atributos, "importancia": modelo.feature_importances_})
    .sort_values("importancia", ascending=False)
    .reset_index(drop=True)
)
importancias.to_csv(SAIDA / "importancia_atributos.csv", index=False)
print("\nTop 10 atributos mais importantes:")
print(importancias.head(10))

# predicoes no conjunto de teste, com coordenadas, para plotar acerto/erro no mapa
pred_df = df.loc[idx_test, ["latitude", "longitude", "uf_original", "bioma_original"]].copy()
pred_df["real"] = y_test.values
pred_df["previsto"] = y_pred
pred_df["acertou"] = pred_df["real"] == pred_df["previsto"]
pred_df.to_csv(SAIDA / "predicoes_teste.csv", index=False)

joblib.dump(modelo, SAIDA / "modelo_rf.joblib")
print(f"\nModelo e metricas salvos em: {SAIDA}")
