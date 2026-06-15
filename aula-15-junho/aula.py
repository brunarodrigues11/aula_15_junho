# 1. Importar as bibliotecas
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# 2. Carregar os dados
dados = pd.read_csv("dataset.csv")

print("Primeiras linhas:")
print(dados.head())

print("\nInformações do dataset:")
print(dados.info())

# 3. Verificar valores faltantes
print("\nValores faltantes:")
print(dados.isnull().sum())

# Caso existam valores faltantes, preencher
# Variáveis numéricas -> média
for coluna in dados.select_dtypes(include=["int64", "float64"]).columns:
    dados[coluna] = dados[coluna].fillna(dados[coluna].mean())

# Variáveis categóricas -> moda
for coluna in dados.select_dtypes(include=["object"]).columns:
    dados[coluna] = dados[coluna].fillna(dados[coluna].mode()[0])

# 4. Transformar variáveis categóricas em numéricas
dados["gender"] = dados["gender"].map({
    "Male": 1,
    "Female": 0
})

# 5. Definir atributos (X)
X = dados[
    [
        "age",
        "gender",
        "bmi",
        "exercise_level",
        "smoking",
        "alcohol",
        "blood_pressure",
        "cholesterol",
        "glucose"
    ]
]

# Definir rótulo (y)
y = dados["heart_disease"]

# 6. Separar dados em treino e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Normalizar os dados
scaler = StandardScaler()

X_treino_escalado = scaler.fit_transform(X_treino)
X_teste_escalado = scaler.transform(X_teste)

# 8. Criar e treinar o modelo
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_treino_escalado, y_treino)

# 9. Fazer previsões
y_pred = modelo.predict(X_teste_escalado)

# 10. Avaliar o modelo
acuracia = accuracy_score(y_teste, y_pred)
precisao = precision_score(y_teste, y_pred)
recall = recall_score(y_teste, y_pred)
f1 = f1_score(y_teste, y_pred)

matriz = confusion_matrix(y_teste, y_pred)
relatorio = classification_report(y_teste, y_pred)

print("\nAcurácia:", acuracia)
print("Precisão:", precisao)
print("Recall:", recall)
print("F1-score:", f1)

print("\nMatriz de Confusão:")
print(matriz)

print("\nRelatório de Classificação:")
print(relatorio)

# 11. Gráfico da matriz de confusão

fig, ax = plt.subplots()

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Sem Doença", "Com Doença"]
)

disp.plot(
    cmap="Blues",
    ax=ax,
    values_format="d",
    colorbar=True
)

# Melhorar a aparência do gráfico
ax.set_title(
    "Matriz de Confusão - Regressão Logística",
    fontsize=16,
    fontweight="bold",
    pad=20
)

ax.set_xlabel(
    "Classe Prevista",
    fontsize=12,
    fontweight="bold"
)

ax.set_ylabel(
    "Classe Real",
    fontsize=12,
    fontweight="bold"
)

# Aumentar o tamanho dos números da matriz
for texto in disp.text_.ravel():
    texto.set_fontsize(16)
    texto.set_fontweight("bold")

plt.tight_layout()
plt.show()