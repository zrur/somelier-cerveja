import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Cada linha eh um "perfil" de exemplo associado a um estilo de cerveja.
# Varias linhas por estilo, com pequenas variacoes, pra o modelo
# aprender o padrao geral em vez de decorar um caso unico.
dados = pd.DataFrame([
    # Pilsen
    ["baixo", "baixo", "baixo", "leve", "churrasco", "nenhum", "Pilsen"],
    ["medio", "baixo", "medio", "leve", "happy_hour", "nenhum", "Pilsen"],
    ["baixo", "medio", "baixo", "leve", "churrasco", "nenhum", "Pilsen"],
    # IPA
    ["alto", "baixo", "alto", "medio", "balada", "frutado", "IPA"],
    ["alto", "baixo", "alto", "medio", "relaxar_sozinho", "frutado", "IPA"],
    ["alto", "medio", "alto", "encorpado", "happy_hour", "frutado", "IPA"],
    # Witbier
    ["baixo", "medio", "baixo", "leve", "jantar", "floral", "Witbier"],
    ["baixo", "medio", "medio", "leve", "happy_hour", "frutado", "Witbier"],
    ["baixo", "alto", "baixo", "leve", "churrasco", "floral", "Witbier"],
    # Stout
    ["medio", "alto", "alto", "encorpado", "relaxar_sozinho", "tostado", "Stout"],
    ["alto", "alto", "alto", "encorpado", "relaxar_sozinho", "tostado", "Stout"],
    ["medio", "alto", "medio", "encorpado", "jantar", "tostado", "Stout"],
    # APA
    ["alto", "baixo", "medio", "medio", "happy_hour", "frutado", "APA"],
    ["medio", "baixo", "medio", "medio", "balada", "frutado", "APA"],
    ["alto", "medio", "medio", "medio", "happy_hour", "nenhum", "APA"],
    # Red Ale
    ["medio", "medio", "medio", "medio", "jantar", "tostado", "Red Ale"],
    ["medio", "alto", "medio", "encorpado", "jantar", "tostado", "Red Ale"],
    ["baixo", "medio", "medio", "medio", "relaxar_sozinho", "tostado", "Red Ale"],
    # Weiss
    ["baixo", "medio", "baixo", "leve", "churrasco", "frutado", "Weiss"],
    ["baixo", "medio", "medio", "medio", "churrasco", "frutado", "Weiss"],
    ["baixo", "alto", "baixo", "leve", "happy_hour", "frutado", "Weiss"],
    # Porter
    ["medio", "alto", "alto", "encorpado", "relaxar_sozinho", "tostado", "Porter"],
    ["medio", "alto", "medio", "encorpado", "relaxar_sozinho", "defumado", "Porter"],
    ["alto", "alto", "alto", "encorpado", "jantar", "tostado", "Porter"],
    # Session IPA
    ["alto", "baixo", "baixo", "leve", "happy_hour", "frutado", "Session IPA"],
    ["alto", "baixo", "baixo", "leve", "balada", "frutado", "Session IPA"],
    ["medio", "baixo", "baixo", "leve", "happy_hour", "nenhum", "Session IPA"],
    # Sour
    ["baixo", "baixo", "baixo", "leve", "relaxar_sozinho", "frutado", "Sour"],
    ["baixo", "medio", "baixo", "leve", "balada", "frutado", "Sour"],
    ["baixo", "baixo", "medio", "leve", "happy_hour", "frutado", "Sour"],
], columns=["amargor", "docura", "teor_alcoolico", "corpo", "ocasiao", "sabor_extra", "estilo"])

# Um LabelEncoder por coluna categorica - reaplicado depois no app
encoders = {}
for coluna in dados.columns:
    le = LabelEncoder()
    dados[coluna] = le.fit_transform(dados[coluna])
    encoders[coluna] = le

X = dados.drop(columns=["estilo"])
y = dados["estilo"]

modelo = RandomForestClassifier(n_estimators=200, random_state=42)
modelo.fit(X, y)

print(f"Acuracia no proprio conjunto de treino: {modelo.score(X, y):.2f}")

with open("modelo_cerveja.pkl", "wb") as f:
    pickle.dump({"modelo": modelo, "encoders": encoders}, f)

print("Modelo e encoders salvos em modelo_cerveja.pkl")
