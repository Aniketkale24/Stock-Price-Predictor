import streamlit as st
from src.data_loader import get_stock_data
from src.preprocessing import preprocess_data
from src.model import train_model
from src.predict import predict_future

st.title("Stock Price Predictor")

ticker = st.text_input("Enter Stock Symbol", "AAPL")

if st.button("Predict"):
    data = get_stock_data(ticker)
    data = preprocess_data(data)

    model, _, _ = train_model(data)
    predictions = predict_future(model, data)

    st.write("Predicted Prices:")
    st.write(predictions)