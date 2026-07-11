import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Download stock data
data = yf.download("AAPL", start="2023-01-01", end="2025-01-01")

# Reset index
data.reset_index(inplace=True)

# Create day number
data["Day"] = range(len(data))

# Features and target
X = data[["Day"]]
y = data["Close"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict next 30 days
future_days = pd.DataFrame({
    "Day": range(len(data), len(data) + 30)
})

predictions = model.predict(future_days)

# Plot
plt.figure(figsize=(10,5))
plt.plot(data["Day"], y, label="Actual Price")
plt.plot(future_days["Day"], predictions, label="Predicted Price")
plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.title("Stock Price Prediction")
plt.legend()
plt.show()

print("Next 30 Day Predictions:")
print(predictions)