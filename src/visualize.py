import matplotlib.pyplot as plt
import pandas as pd

def plot_data(data, predictions):
    plt.figure(figsize=(10,5))

    # Plot actual data
    plt.plot(data.index, data['Close'], label='Actual Price')

    # Create future dates
    last_date = data.index[-1]
    future_dates = pd.date_range(start=last_date, periods=30, freq='D')

    # Plot predictions correctly
    plt.plot(future_dates, predictions, label='Predicted Price')

    plt.legend()
    plt.show()