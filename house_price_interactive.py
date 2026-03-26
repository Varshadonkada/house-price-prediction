import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ----------------------------------------------------
# Step 1: Prepare and Train the Model (Same as before)
# ----------------------------------------------------
print("--- Training Your House Price Predictor ---")
california = fetch_california_housing()
X = pd.DataFrame(california.data, columns=california.feature_names)
y = pd.Series(california.target)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# We use 50 estimators so it trains faster for this demo
rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
rf_model.fit(X_train_scaled, y_train)

print("Model Training Complete!\n")

# ----------------------------------------------------
# Step 2: Prediction Function
# ----------------------------------------------------
def predict_price(income, age, rooms, bedrooms, population, occupancy, lat, lng):
    input_data = np.array([[income, age, rooms, bedrooms, population, occupancy, lat, lng]])
    input_scaled = scaler.transform(input_data)
    prediction = rf_model.predict(input_scaled)
    return prediction[0] * 100000

# ----------------------------------------------------
# Step 3: Interactive User Input
# ----------------------------------------------------
print("Ready to predict! Please enter the house details:")

try:
    # Ask the user for inputs
    inc = float(input("1. Median Income (in $10k, e.g., 8.3): "))
    age = float(input("2. House Age (Years, e.g., 41): "))
    rooms = float(input("3. Average Rooms (e.g., 6.5): "))
    beds = float(input("4. Average Bedrooms (e.g., 1.0): "))
    pop = float(input("5. Area Population (e.g., 320): "))
    occ = float(input("6. Average Household Occupancy (e.g., 2.5): "))
    lat = float(input("7. Latitude (e.g., 37.88): "))
    lng = float(input("8. Longitude (e.g., -122.23): "))

    # Get the prediction
    final_price = predict_price(inc, age, rooms, beds, pop, occ, lat, lng)

    print("\n" + "="*30)
    print(f"ESTIMATED HOUSE PRICE: ${final_price:,.2f}")
    print("="*30)

except ValueError:
    print("\nError: Please enter numbers only!")
except Exception as e:
    print(f"\nAn error occurred: {e}")
