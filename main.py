from src.data_loader import get_stock_data
from src.preprocessing import preprocess_data
from src.model import train_model
from src.predict import predict_future
from src.visualize import plot_data

# Step 1: Load data
data = get_stock_data("AAPL")

# Step 2: Preprocess
data = preprocess_data(data)

# Step 3: Train model
model, X_test, y_test = train_model(data)

# Step 4: Predict
predictions = predict_future(model, data)
print("Next 30 days prediction:")
print(predictions)

# Step 5: Plot
plot_data(data, predictions)