import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("../data/car.csv")

# Features and target
# Replace 'Price' with your actual target column name if different
x = df.drop("Price", axis=1)
y = df["Price"]

# Convert categorical columns to numerical
x = pd.get_dummies(x, drop_first=True)

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Random Forest Regressor model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    random_state=42
)

# Train model
model.fit(x_train, y_train)

# Save scaler and model
joblib.dump(scaler, "../models/scaler.pkl")
joblib.dump(model, "../models/random_regressor.pkl")

print("Regression model saved successfully")