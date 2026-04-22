import numpy as np

def predict_future(model, data):
    X_future = data.drop(['Prediction'], axis=1).tail(30)
    X_future = np.array(X_future)

    predictions = model.predict(X_future)
    return predictions