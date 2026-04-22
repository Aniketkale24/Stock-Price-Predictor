import pandas as pd

def preprocess_data(data):
    data = data[['Close']]
    data['Prediction'] = data['Close'].shift(-30)
    return data