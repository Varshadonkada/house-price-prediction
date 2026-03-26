import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# -------------------------------------------------------------------------
# STEP 1: LOADING THE DATASET
# -------------------------------------------------------------------------
print("1. Loading the California Housing dataset...")
data_bundle = fetch_california_housing()

# Create a 'DataFrame' (like an Excel sheet) with our features (X)
df = pd.DataFrame(data_bundle.data, columns=data_bundle.feature_names)

# Add our target column (y) - 'Price' - to the DataFrame
df['Price'] = data_bundle.target

# -------------------------------------------------------------------------
# STEP 2: HANDLING MISSING VALUES (The "Cleaning" Step)
# -------------------------------------------------------------------------
# Note: The built-in California dataset is already clean (0 missing values).
# However, in real life, data is messy! 
# Let's pretend there are some missing values to show you how to fix them.

# Check for missing values (currently should be all zeros)
# print(df.isnull().sum()) 

# If you had missing values, you could use this one line to fill them:
# 'filna' = fill null values with the mean (average) of that column
df = df.fillna(df.mean()) 
print("2. Missing values handled (filled any empty spots with the average).")

# -------------------------------------------------------------------------
# STEP 3: FEATURE SELECTION
# -------------------------------------------------------------------------
# Which columns help predict the price? 
# For this example, let's pick 3 important ones:
# MedInc (Median Income), HouseAge, and AveRooms
selected_features = ['MedInc', 'HouseAge', 'AveRooms']

X = df[selected_features] # Our Inputs
y = df['Price']           # Our Output (Target)
print(f"3. Feature selection complete. Using: {selected_features}")

# -------------------------------------------------------------------------
# STEP 4: TRAIN-TEST SPLIT
# -------------------------------------------------------------------------
# We split our data: 80% for learning (training) and 20% for testing.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("4. Data split: 80% Training, 20% Testing.")

# -------------------------------------------------------------------------
# STEP 5: LINEAR REGRESSION MODEL
# -------------------------------------------------------------------------
# Initialize the algorithm
model = LinearRegression()

# Train the model (This is where the magic happens!)
model.fit(X_train, y_train)
print("5. Linear Regression model trained successfully.")

# -------------------------------------------------------------------------
# STEP 6: ACCURACY / R2 SCORE
# -------------------------------------------------------------------------
# Ask the model to guess the prices for the 20% 'Testing' data it hasn't seen
predictions = model.predict(X_test)

# R2 Score (Accuracy): 1.0 is a perfect score, 0.0 means the model is guessing.
score = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("\n--- PERFORMANCE RESULTS ---")
print(f"Accuracy (R2 Score): {score:.4f} (Where 1.0 is perfect)")
print(f"Average Error (MAE): ${mae * 100000:,.0f}")

# -------------------------------------------------------------------------
# STEP 7: SAMPLE PREDICTION (Your first guess!)
# -------------------------------------------------------------------------
print("\n7. Making a sample prediction for a NEW house...")

# We have a house with: Median Income: 5.0, Age: 30 years, Rooms: 6
new_house_data = np.array([[5.0, 30.0, 6.0]])

# Ask the model for the price
predicted_price = model.predict(new_house_data)

# Convert from dataset units ($100,000s) to normal dollars
final_price = predicted_price[0] * 100000
print(f"Prediction: This house is likely worth about ${final_price:,.2f}")
