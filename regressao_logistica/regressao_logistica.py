import os                                   # monta o caminho do CSV de forma portavel
import numpy as np                          # operacoes numericas (exp, arrays)
import pandas as pd                         # leitura e manipulacao do CSV
import matplotlib.pyplot as plt             # graficos

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler       # padronizacao z-score
from sklearn.linear_model import LogisticRegression    # o modelo
from sklearn.pipeline import Pipeline                  # encadeia pre-processamento + modelo
from sklearn.dummy import DummyClassifier              # linha de base para comparacao
from sklearn.metrics import (
    accuracy_score,             # fracao de acertos
    classification_report,      # precisao, revocacao e F1 por classe
    confusion_matrix,           # VP, VN, FP, FN
    roc_auc_score,              # area sob a curva ROC
    ConfusionMatrixDisplay,     # grafico da matriz de confusao
    RocCurveDisplay,            # grafico da curva ROC
)

pasta = os.path.dirname(os.path.abspath(__file__)) #pasta deste script
dados = pd.read_csv(os.path.join(pasta, "seguranca_publica_roubos.csv"))

print("Formato do dataset: ", dados.shape)
print(dados.head(), "\n")
print(dados.isna().sum().sum(), " valores faltantes\n") #confere se há dados ausentes

X = dados.drop(columns="ocorreu_roubo") #features: todas as colunas menos o alvo
y = dados["ocorreu_roubo"] #alvo: 0 = sem roubo, 1 = roubo

print("Distribuição das classes:")
print(y.value_counts(normalize=True).round(3), "\n") #proporção de cada classe

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
print("Treino: ", X_treino.shape, " | Teste: ", X_teste.shape, "\n")

modelo = Pipeline([
    ("padronizacao", StandardScaler()),
    ("logistica", LogisticRegression(
        C=1.0,              # inverso da forca de regularizacao (menor C = mais regularizacao)
        max_iter=1000,      # limite de iteracoes do otimizador (lbfgs por padrao)
        random_state=42,
    )),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(modelo, X_treino, y_treino, cv=cv, scoring="accuracy")
print(f"Validacao cruzada (5 folds): acuracia = {scores.mean():.3f} +/- {scores.std():.3f}\n")

modelo.fit(X_treino, y_treino) # treinamento final

y_pred = modelo.predict(X_teste)
y_prob = modelo.predict_proba(X_teste)[:, 1] # probabilidade da classe 1

print(f"Acuracia do teste: {accuracy_score(y_teste, y_pred):.3f}")
print(f"AUC-ROC no teste: {roc_auc_score(y_teste, y_prob):.3f}\n")

print("Matriz de confusao (linhas = real, colunas = previsto):")
print(confusion_matrix(y_teste, y_pred), "\n")

# Precisão: dos locais que o modelo apontou como roubo, quantos tiveram roubo.
# Revocação (recall): dos roubos reais, quantos o modelo detectou
# F1: média harmonica entre precisão e revocação
print(classification_report(y_teste, y_pred, target_names=["sem roubo", "roubo"]))

# Linha de base: um classificador que sempre chuta a classe mais frequente
# O modelo só tem valor se superar essa referência
baseline = DummyClassifier(strategy="most_frequent").fit(X_treino, y_treino)
print(f"Acuracia da linha de base: {baseline.score(X_teste, y_teste):.3f}\n")

logistica = modelo.named_steps["logistica"]
coeficientes = pd.DataFrame({
    "feature": X.columns,
    "peso": logistica.coef_[0],              # coef_ tem formato (1, n_features) no caso binario
    "odds_ratio": np.exp(logistica.coef_[0]),
}).sort_values("peso", key=abs, ascending=False)   # ordena pelo efeito mais forte

print("Coeficientes (features padronizadas):")
print(coeficientes.round(3).to_string(index=False))
print(f"Intercepto (vies): {logistica.intercept_[0]:.3f}\n")

novo_local = pd.DataFrame([{
    "periodo_noturno": 1,
    "fim_de_semana": 1,
    "indice_iluminacao": 0.30,      # rua mal iluminada
    "distancia_delegacia_km": 6.0,
    "rondas_semana": 2,
    "cameras_monitoramento": 0,
    "fluxo_pedestres_hora": 80,
    "taxa_desemprego_bairro": 15.0,
}])
prob = modelo.predict_proba(novo_local)[0, 1]
print(f"Novo local -> probabilidade de roubo: {prob:.3f} | classe: {modelo.predict(novo_local)[0]}")

fig, eixos = plt.subplots(1, 2, figsize=(11, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_teste, y_pred, display_labels=["sem roubo", "roubo"], cmap="Blues", ax=eixos[0]
)
eixos[0].set_title("Matriz de confusao (teste)")

RocCurveDisplay.from_predictions(y_teste, y_prob, ax=eixos[1], name="Regressao logistica")
eixos[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Aleatorio")  # referencia
eixos[1].set_title("Curva ROC (teste)")
eixos[1].legend()

plt.tight_layout()
plt.show()