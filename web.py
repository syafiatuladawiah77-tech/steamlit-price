import streamlit as st
import pandas as pd
import joblib

# Load model dan preprocessing
model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💎 Diamond Price Prediction")

st.write("Masukkan data diamond untuk memprediksi harga.")

# INPUT USER
carat = st.number_input("Carat", value=0.23)
cut = st.selectbox("Cut", ["Fair","Good","Very Good","Premium","Ideal"])
color = st.selectbox("Color", ["D","E","F","G","H","I","J"])
clarity = st.selectbox("Clarity", ["I1","SI2","SI1","VS2","VS1","VVS2","VVS1","IF"])

depth = st.number_input("Depth", value=61.5)
table = st.number_input("Table", value=55.0)

x = st.number_input("Length (x)", value=3.95)
y = st.number_input("Width (y)", value=3.98)
z = st.number_input("Height (z)", value=2.43)

if st.button("Predict Price"):

    # Encode kategori
    cat = pd.DataFrame([[cut,color,clarity]],
                       columns=["cut","color","clarity"])

    cat_encoded = encoder.transform(cat)

    cut_enc = cat_encoded[0][0]
    color_enc = cat_encoded[0][1]
    clarity_enc = cat_encoded[0][2]

    # Buat dataframe dengan urutan sama seperti training
    input_df = pd.DataFrame({
        "carat":[carat],
        "cut":[cut_enc],
        "color":[color_enc],
        "clarity":[clarity_enc],
        "depth":[depth],
        "table":[table],
        "x":[x],
        "y":[y],
        "z":[z]
    })

    # Scaling
    input_scaled = scaler.transform(input_df)

    # Prediksi
    prediction = model.predict(input_scaled)

    st.success(f"Predicted Price: ${prediction[0]:,.2f}")