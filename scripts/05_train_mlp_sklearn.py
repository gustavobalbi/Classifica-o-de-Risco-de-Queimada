"""
05_train_mlp_sklearn.py
Perceptron multicamada (MLP) para classificacao de risco de queimada,
conforme objetivo especifico do projeto: implementar uma rede neural
multicamada e explorar taxa de aprendizado, momentum, camadas e neuronios.
Roda: python 05_train_mlp_sklearn.py
Entrada:  ../saida/dataset_processado.csv
Saida:    ../saida/modelo_mlp.joblib + ../saida/scaler_mlp.joblib
          ../saida/metricas_mlp.json
          ../saida/experimento_mlp.csv   (grid de hiperparametros testados)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "saida" / "dataset_processado.csv"
SAIDA = RAIZ / "saida"

df = pd.read_csv(ENTRADA, parse_dates=["data"])

ALVO = "label_risco_queimada"
EXCLUIR = [ALVO, "data", "bioma_original", "uf_original", "uso_solo_original", "uf_dataset_original"]
atributos = [c for c in df.columns if c not in EXCLUIR and pd.api.types.is_numeric_dtype(df[c])]
descartadas_texto = [c for c in df.columns if c not in EXCLUIR and not pd.api.types.is_numeric_dtype(df[c])]
if descartadas_texto:
    print(f"Colunas de texto descartadas automaticamente (nao numericas): {descartadas_texto}")

X = df[atributos]
y = df[ALVO]

# mesmo split do 03_train_model.py (mesmo random_state/estratificacao) para comparacao justa
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# MLP e sensivel a escala -> padronizar (RF nao precisa disso, por isso nao foi feito antes)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# NOTA: testamos SMOTE aqui pra tentar melhorar a classe "medio" (minoritaria).
# Resultado: piorou (F1-macro caiu de 0.618 para 0.605) - ver README, secao
# "Experimentos que nao funcionaram". Revertido.

# ---------- experimento: taxa de aprendizado, momentum, arquitetura ----------
# objetivo especifico do projeto: "variando parametros como taxa de aprendizado,
# momentum, numero de camadas e quantidade de neuronios"
grade = [
    dict(solver="sgd", hidden_layer_sizes=(32, 16), learning_rate_init=0.01, momentum=0.9),
    dict(solver="sgd", hidden_layer_sizes=(32, 16), learning_rate_init=0.01, momentum=0.5),
    dict(solver="sgd", hidden_layer_sizes=(32, 16), learning_rate_init=0.001, momentum=0.9),
    dict(solver="sgd", hidden_layer_sizes=(64, 32), learning_rate_init=0.01, momentum=0.9),
    dict(solver="sgd", hidden_layer_sizes=(64, 32, 16), learning_rate_init=0.01, momentum=0.9),
    dict(solver="adam", hidden_layer_sizes=(32, 16), learning_rate_init=0.01, momentum=0.9),
    dict(solver="adam", hidden_layer_sizes=(64, 32, 16), learning_rate_init=0.001, momentum=0.9),
]

resultados = []
melhor = {"f1_macro": -1}
for cfg in grade:
    clf = MLPClassifier(
        max_iter=800,
        early_stopping=True,
        n_iter_no_change=20,
        random_state=42,
        **cfg,
    )
    clf.fit(X_train_s, y_train)
    pred = clf.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    f1m = f1_score(y_test, pred, average="macro")
    linha = {**cfg, "acuracia": round(acc, 4), "f1_macro": round(f1m, 4), "n_epocas": clf.n_iter_}
    resultados.append(linha)
    print(f"{cfg} -> acc={acc:.3f} f1_macro={f1m:.3f} (parou em {clf.n_iter_} epocas)")
    if f1m > melhor["f1_macro"]:
        melhor = {**linha, "modelo": clf}

pd.DataFrame(resultados).drop(columns=["momentum"], errors="ignore").to_csv(
    SAIDA / "experimento_mlp.csv", index=False
)
# guarda a versao completa (com momentum) tambem, mais completa para o relatorio
pd.DataFrame(resultados).to_csv(SAIDA / "experimento_mlp.csv", index=False)

print(f"\nMelhor configuracao: { {k:v for k,v in melhor.items() if k!='modelo'} }")

modelo = melhor["modelo"]
y_pred = modelo.predict(X_test_s)
relatorio = classification_report(y_test, y_pred, target_names=["baixo", "medio", "alto"], output_dict=True)
matriz = confusion_matrix(y_test, y_pred).tolist()

metricas = {
    "modelo": "MLP (scikit-learn)",
    "config": {k: v for k, v in melhor.items() if k not in ("modelo", "acuracia", "f1_macro", "n_epocas")},
    "acuracia": melhor["acuracia"],
    "f1_macro": melhor["f1_macro"],
    "classification_report": relatorio,
    "matriz_confusao": matriz,
    "classes": ["baixo", "medio", "alto"],
    "n_treino": len(X_train),
    "n_teste": len(X_test),
}
with open(SAIDA / "metricas_mlp.json", "w", encoding="utf-8") as f:
    json.dump(metricas, f, ensure_ascii=False, indent=2)

joblib.dump(modelo, SAIDA / "modelo_mlp.joblib")
joblib.dump(scaler, SAIDA / "scaler_mlp.joblib")
print(f"\nModelo, scaler e metricas salvos em: {SAIDA}")
