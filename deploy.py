import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Sommelier de Cerveja com IA", page_icon="🍺")

# Carrega modelo + encoders salvos no treino
with open("modelo_cerveja.pkl", "rb") as f:
    pacote = pickle.load(f)

modelo = pacote["modelo"]
encoders = pacote["encoders"]

# Descricoes usadas no resultado final
descricoes = {
    "Pilsen": "Leve, refrescante e amarga na medida certa — a queridinha do churrasco.",
    "IPA": "Lupulada, amarga e aromática — pra quem gosta de personalidade no copo.",
    "Witbier": "Leve, cítrica e com notas florais — refrescante e elegante.",
    "Stout": "Encorpada, com notas de café e chocolate — perfeita pra uma noite tranquila.",
    "APA": "Equilíbrio entre lúpulo e malte, com toque frutado — versátil pra qualquer ocasião.",
    "Red Ale": "Doçura de caramelo com amargor moderado — boa companhia pro jantar.",
    "Weiss": "Leve e frutada, com notas de banana e cravo — clássica pra dias quentes.",
    "Porter": "Encorpada e adocicada, com toques de chocolate e torra — ótima pra relaxar sozinho.",
    "Session IPA": "Toda a personalidade lupulada da IPA, só que mais leve — dá pra tomar mais de uma.",
    "Sour": "Ácida e refrescante, foge do tradicional — pra quem gosta de experimentar.",
}

st.title("🍺 Sommelier de Cerveja com IA")
st.write("Responda algumas perguntas rápidas e descubra qual estilo de cerveja combina com você.")

col1, col2 = st.columns(2)
with col1:
    amargor = st.select_slider("Amargor que você curte", options=["baixo", "medio", "alto"])
    docura = st.select_slider("Doçura que você curte", options=["baixo", "medio", "alto"])
    teor_alcoolico = st.select_slider("Teor alcoólico preferido", options=["baixo", "medio", "alto"])
with col2:
    corpo = st.select_slider("Corpo da cerveja", options=["leve", "medio", "encorpado"])
    ocasiao = st.selectbox("Ocasião", ["churrasco", "happy_hour", "jantar", "relaxar_sozinho", "balada"])
    sabor_extra = st.selectbox("Sabor extra que você gosta", ["frutado", "defumado", "tostado", "floral", "nenhum"])

if st.button("Descobrir minha cerveja 🍻", use_container_width=True):
    entrada = pd.DataFrame({
        "amargor": [encoders["amargor"].transform([amargor])[0]],
        "docura": [encoders["docura"].transform([docura])[0]],
        "teor_alcoolico": [encoders["teor_alcoolico"].transform([teor_alcoolico])[0]],
        "corpo": [encoders["corpo"].transform([corpo])[0]],
        "ocasiao": [encoders["ocasiao"].transform([ocasiao])[0]],
        "sabor_extra": [encoders["sabor_extra"].transform([sabor_extra])[0]],
    })

    probabilidades = modelo.predict_proba(entrada)[0]
    estilos_codificados = modelo.classes_
    estilos = encoders["estilo"].inverse_transform(estilos_codificados)

    resultado = pd.Series(probabilidades, index=estilos).sort_values(ascending=False)
    top_estilo = resultado.index[0]

    st.success(f"Sua cerveja é: **{top_estilo}** 🍺")
    st.write(descricoes[top_estilo])

    st.write("Compatibilidade com outros estilos:")
    top3 = resultado.head(3) * 100
    st.bar_chart(top3)
