import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("sales_data.csv")

# Convert months into numbers
data["Month_Number"] = range(1, len(data) + 1)

# Features and target
X = data[["Month_Number"]]
y = data["Sales"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict future sales
future_months = [[13], [14], [15]]

predictions = model.predict(future_months)

# Print predictions
print("Future Sales Predictions:")
for i, pred in enumerate(predictions, start=13):
    print(f"Month {i}: {pred:.2f}")

# Plot graph
plt.scatter(data["Month_Number"], data["Sales"], color="blue")
plt.plot(data["Month_Number"], model.predict(X), color="red")

# Future prediction points
plt.scatter([13,14,15], predictions, color="green")

plt.xlabel("Month Number")
plt.ylabel("Sales")
plt.title("Sales Forecasting")

plt.show()