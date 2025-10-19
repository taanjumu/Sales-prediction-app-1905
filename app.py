import streamlit as st
import pandas as pd
import joblib

st.title("📈 Regression Model Deployment: 67130701905")

# Step 1: Load the model
model = joblib.load("model-reg-67130701905.pkl")
st.success("✅ Model loaded successfully!")

# Step 2: User Input
st.subheader("Input Advertising Budget")
youtube = st.number_input("YouTube", min_value=0.0, max_value=400.0, value=50.0)
tiktok = st.number_input("TikTok", min_value=0.0, max_value=400.0, value=50.0)
instagram = st.number_input("Instagram", min_value=0.0, max_value=400.0, value=50.0)

# Step 3: Make Prediction
if st.button("Predict Sales"):
    new_data = pd.DataFrame(
        [[youtube, tiktok, instagram]],
        columns=["youtube", "tiktok", "instagram"]
    )
    prediction = model.predict(new_data)[0]
    st.metric("📊 Estimated Sales", f"{prediction:,.2f}")
