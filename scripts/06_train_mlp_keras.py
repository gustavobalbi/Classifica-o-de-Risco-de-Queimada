"""
06_train_mlp_keras.py
Mesmo problema (classificacao de risco de queimada), agora com Keras/TensorFlow,
conforme a metodologia do projeto ("Implementacoes de Redes Neurais Profundas
usando frameworks keras/tensorflow"). Gera tambem as curvas de treino/validacao
(loss e acuracia por epoca), uteis para discutir generalizacao no relatorio.

Treina DUAS variantes, para comparacao explicita:
  - sem_peso: treino normal (class_weight=None)
  - com_peso: com class_weight="balanced" (compensa a classe "medio",
    minoritaria) - mesmo espirito do class_weight="balanced" ja usado no
    Random Forest (03_train_model.py)

Resultado observado (documentado tambem no README, "Experimentos que nao
funcionaram"): o peso por classe aumenta o recall da classe "medio" mas piora
a acuracia geral e o F1-macro fica praticamente igual - mais uma evidencia de
que "medio" se sobrepoe com as classes vizinhas no espaco de atributos.

Roda: python 06_train_mlp_keras.py
Entrada:  ../saida/dataset_processado.csv
Saida:    ../saida/modelo_mlp_keras.keras          (variante sem_peso, usada
          na comparacao principal com RF/MLP-sklearn - melhor F1-macro)
          ../saida/metricas_mlp_keras.json          (variante sem_peso)
          ../saida/historico_treino_keras.json      (variante sem_peso)
          ../saida/metricas_mlp_keras_variantes.json (as duas, para a tabela
          comparativa "sem peso x com peso" no relatorio)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

tf.random.set_seed(42)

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

X = df[atributos].astype("float32")
y = df[ALVO]

# mesmo split usado no RF e no MLP-sklearn, para comparacao justa
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train).astype("float32")
X_test_s = scaler.transform(X_test).astype("float32")
y_train_a = y_train.to_numpy()
y_test_a = y_test.to_numpy()


def construir_modelo():
    modelo = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_s.shape[1],)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    # SGD com momentum explicito -> demonstra o algoritmo de treinamento pedido
    # no objetivo do projeto (backpropagation + momentum)
    otimizador = tf.keras.optimizers.SGD(learning_rate=0.05, momentum=0.9)
    modelo.compile(optimizer=otimizador, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return modelo


def treinar_e_avaliar(nome_variante: str, usar_peso: bool):
    print(f"\n{'='*60}\nVariante: {nome_variante} (class_weight={'balanced' if usar_peso else 'None'})\n{'='*60}")
    tf.random.set_seed(42)
    modelo = construir_modelo()

    peso_por_classe = None
    if usar_peso:
        classes_presentes = np.unique(y_train_a)
        pesos = compute_class_weight("balanced", classes=classes_presentes, y=y_train_a)
        peso_por_classe = {int(c): float(p) for c, p in zip(classes_presentes, pesos)}
        print(f"Pesos por classe: {peso_por_classe}")

    parada_antecipada = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=25, restore_best_weights=True
    )
    historico = modelo.fit(
        X_train_s, y_train_a,
        validation_split=0.2,
        epochs=300,
        batch_size=16,
        callbacks=[parada_antecipada],
        class_weight=peso_por_classe,
        verbose=2,
    )

    probs = modelo.predict(X_test_s, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    relatorio = classification_report(y_test_a, y_pred, target_names=["baixo", "medio", "alto"], output_dict=True)
    matriz = confusion_matrix(y_test_a, y_pred).tolist()
    acc = float(np.mean(y_pred == y_test_a))
    f1_macro = relatorio["macro avg"]["f1-score"]

    print(f"\nAcuracia ({nome_variante}): {acc:.3f} | F1-macro: {f1_macro:.3f}")
    print(classification_report(y_test_a, y_pred, target_names=["baixo", "medio", "alto"]))

    metricas = {
        "modelo": "MLP (Keras/TensorFlow)",
        "variante": nome_variante,
        "config": {
            "arquitetura": "64 -> dropout(0.2) -> 32 -> 16 -> 3(softmax)",
            "otimizador": "SGD", "learning_rate": 0.05, "momentum": 0.9,
            "class_weight": "balanced" if usar_peso else None,
            "epocas_treinadas": len(historico.history["loss"]),
        },
        "acuracia": round(acc, 4),
        "f1_macro": round(f1_macro, 4),
        "classification_report": relatorio,
        "matriz_confusao": matriz,
        "classes": ["baixo", "medio", "alto"],
        "n_treino": len(X_train),
        "n_teste": len(X_test),
    }
    hist_json = {
        "loss": historico.history["loss"],
        "val_loss": historico.history["val_loss"],
        "accuracy": historico.history["accuracy"],
        "val_accuracy": historico.history["val_accuracy"],
    }
    return modelo, metricas, hist_json


modelo_sem, metricas_sem, hist_sem = treinar_e_avaliar("sem_peso", usar_peso=False)
modelo_com, metricas_com, hist_com = treinar_e_avaliar("com_peso", usar_peso=True)

# ---------------------------------------------------------------------------
# variante principal usada na comparacao com RF/MLP-sklearn: a de melhor
# F1-macro (nos nossos testes, "sem_peso" levou por pouco - ver README)
# ---------------------------------------------------------------------------
if metricas_sem["f1_macro"] >= metricas_com["f1_macro"]:
    principal_modelo, principal_metricas, principal_hist = modelo_sem, metricas_sem, hist_sem
else:
    principal_modelo, principal_metricas, principal_hist = modelo_com, metricas_com, hist_com

print(f"\nVariante escolhida para a comparacao principal: {principal_metricas['variante']} "
      f"(F1-macro {principal_metricas['f1_macro']:.3f})")

with open(SAIDA / "metricas_mlp_keras.json", "w", encoding="utf-8") as f:
    json.dump(principal_metricas, f, ensure_ascii=False, indent=2)
with open(SAIDA / "historico_treino_keras.json", "w", encoding="utf-8") as f:
    json.dump(principal_hist, f)
principal_modelo.save(SAIDA / "modelo_mlp_keras.keras")

# ambas as variantes, para a tabela comparativa "sem peso x com peso" no relatorio
with open(SAIDA / "metricas_mlp_keras_variantes.json", "w", encoding="utf-8") as f:
    json.dump({"sem_peso": metricas_sem, "com_peso": metricas_com}, f, ensure_ascii=False, indent=2)

print(f"\nModelo, historico e metricas salvos em: {SAIDA}")
