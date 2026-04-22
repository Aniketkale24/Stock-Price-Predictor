from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import numpy as np
import joblib

def train_model(data):
    # Features and target
    X = np.array(data.drop(['Prediction'], axis=1))[:-30]
    y = np.array(data['Prediction'])[:-30]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Prediction for evaluation
    y_pred = model.predict(X_test)

    # Accuracy
    score = r2_score(y_test, y_pred)
    print("Model Accuracy (R2 Score):", score)

    # Save model (optional but good)
    joblib.dump(model, "models/model.pkl")

    return model, X_test, y_test