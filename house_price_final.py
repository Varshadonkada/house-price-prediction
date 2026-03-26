import pandas as pd
import numpy as np
import joblib  # This library is used for saving and loading models
import os
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# filenames for our saved files
MODEL_FILE = 'house_model.joblib'
SCALER_FILE = 'scaler.joblib'

def train_and_save():
    print("--- Training and Saving Your Model (This only happens ONCE) ---")
    california = fetch_california_housing()
    X = pd.DataFrame(california.data, columns=california.feature_names)
    y = pd.Series(california.target)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train the Random Forest
    rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    
    # SAVE the model and the scaler to your computer!
    joblib.dump(rf_model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    print(f"Success! Model saved to {MODEL_FILE} and Scaler saved to {SCALER_FILE}\n")

def load_and_predict():
    print("--- Loading Your Saved Model (Instant Prediction) ---")
    
    # Check if files exist
    if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
        print("Model files not found! Training them first...")
        train_and_save()
    
    # LOAD the files from your computer
    loaded_model = joblib.load(MODEL_FILE)
    loaded_scaler = joblib.load(SCALER_FILE)
    
    # Try an instant prediction
    # [Income, Age, Rooms, Bedrooms, Population, Occupancy, Lat, Lng]
    test_data = np.array([[8.32, 41.0, 6.98, 1.02, 322.0, 2.56, 37.88, -122.23]])
    
    # We MUST scale our data exactly like we did during training!
    test_scaled = loaded_scaler.transform(test_data)
    
    prediction = loaded_model.predict(test_scaled)
    print(f"Instant Prediction from saved model: ${prediction[0] * 100000:,.2f}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # If the file doesn't exist yet, it trains and saves it. 
    # If it DOES exist, it loads it instantly!
    load_and_predict()
