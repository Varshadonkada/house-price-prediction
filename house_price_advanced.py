import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor  # A more powerful "ensemble" model
from sklearn.preprocessing import StandardScaler      # To scale our data for better results
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ----------------------------------------------------
# Step 1: Load and Prepare Data
# ----------------------------------------------------
print("Loading California Housing data...")
california = fetch_california_housing()
X = pd.DataFrame(california.data, columns=california.feature_names)
y = pd.Series(california.target)

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------------------------------
# Step 2: Feature Scaling (New Step!)
# ----------------------------------------------------
# Machine learning models often perform better when all inputs are on the same scale (e.g., 0 to 1)
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------
# Step 3: Training a Random Forest (Advanced Model)
# ----------------------------------------------------
# Random Forest uses hundreds of "Decision Trees" to make a better guess
print("Training Random Forest Regressor (this may take a few seconds)...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# ----------------------------------------------------
# Step 4: Compare with Linear Regression
# ----------------------------------------------------
print("Evaluating Random Forest...")
predictions = rf_model.predict(X_test_scaled)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\n--- NEW Model Results (Random Forest) ---")
print(f"Mean Absolute Error (MAE): ${mae * 100000:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse * 100000:,.2f}")
print("(Note: These errors should be lower than Linear Regression!)")

# ----------------------------------------------------
# Step 5: Interactive Prediction Function
# ----------------------------------------------------
def predict_my_house(income, age, rooms, bedrooms, population, occupancy, lat, lng):
    # Prepare the input data
    input_data = np.array([[income, age, rooms, bedrooms, population, occupancy, lat, lng]])
    # MUST scale the data using the same scaler we used for training!
    input_scaled = scaler.transform(input_data)
    
    prediction = rf_model.predict(input_scaled)
    return prediction[0] * 100000

print("\n--- Example Prediction ---")
# Example: High income area, older house
est_price = predict_my_house(8.5, 40, 7, 1, 300, 2.5, 37.8, -122.2)
print(f"Estimated Price for our custom house: ${est_price:,.2f}")

# Save a comparison plot
plt.figure(figsize=(8,6))
plt.scatter(y_test, predictions, alpha=0.3, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.title("Random Forest: Actual vs Predicted")
plt.xlabel("Actual Prices ($100k)")
plt.ylabel("Predicted Prices ($100k)")
plt.savefig("advanced_house_prices_plot.png")
print("\nNew comparison plot saved as 'advanced_house_prices_plot.png'")
