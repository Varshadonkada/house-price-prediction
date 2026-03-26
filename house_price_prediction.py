import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("Loading dataset...")
california = fetch_california_housing()
X = pd.DataFrame(california.data, columns=california.feature_names)
y = pd.Series(california.target) 

print("Preprocessing: Splitting into Train and Test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)

print("Evaluating Model...")
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\n--- Model Evaluation Results ---")
print(f"Mean Absolute Error (MAE): ${mae * 100000:,.0f}")
print(f"Root Mean Squared Error (RMSE): ${rmse * 100000:,.0f}")

print("\nGenerating scatter plot: 'house_prices_plot.png'...")
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.5)
plt.xlabel("Actual Prices ($100,000s)")
plt.ylabel("Predicted Prices ($100,000s)")
plt.title("Actual vs Predicted House Prices")
# Plot a perfect red line (Where Actual == Predicted)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.savefig("house_prices_plot.png")
print("Plot saved successfully.")

print("\n--- Predicting a Custom New House ---")
my_custom_house = np.array([[8.3, 41.0, 6.9, 1.0, 322.0, 2.5, 37.88, -122.23]])
predicted_price = model.predict(my_custom_house)
print(f"The model predicts the new house is worth: ${predicted_price[0] * 100000:,.0f}")
