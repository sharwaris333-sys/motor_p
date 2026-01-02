# =========================================
# Failure Risk Prediction Model (Regression)
# BE Final Year Project
# =========================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------------------
# 1. Load Dataset
# -----------------------------------------
print("Loading dataset...")
df = pd.read_excel("Motor_Dataset.xlsx")
print("Dataset loaded successfully")


# -----------------------------------------
# 2. Select INPUT features
# (Only sensor data – NO leakage)
# -----------------------------------------
X = df.drop(columns=[
    "Motor_Health",
    "Fault_Type",
    "Failure_Risk (%)",
    "Maintenance_Action",
    "Efficiency (%)"
])

# Target variable (what we want to predict)
y = df["Failure_Risk (%)"]


# -----------------------------------------
# 3. Train–Test Split
# -----------------------------------------
print("Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------------------
# 4. Feature Scaling
# (IMPORTANT for regression)
# -----------------------------------------
print("Scaling features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# -----------------------------------------
# 5. Train Linear Regression Model
# -----------------------------------------
print("Training Failure Risk regression model...")

model = LinearRegression()
model.fit(X_train_scaled, y_train)


# -----------------------------------------
# 6. Prediction
# -----------------------------------------
y_pred = model.predict(X_test_scaled)


# -----------------------------------------
# 7. Evaluation (REAL metrics)
# -----------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)


# -----------------------------------------
# 8. Graph: Actual vs Predicted
# -----------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Failure Risk (%)")
plt.ylabel("Predicted Failure Risk (%)")
plt.title("Actual vs Predicted Failure Risk")

# Perfect prediction reference line
plt.plot([0, 100], [0, 100], linestyle="--")

plt.tight_layout()
plt.show()


# -----------------------------------------
# 9. Save Model
# -----------------------------------------
joblib.dump(model, "failure_risk_model.pkl")
joblib.dump(scaler, "failure_risk_scaler.pkl")

print("\nFailure Risk Model saved successfully!")
print("Files created:")
print("- failure_risk_model.pkl")
print("- failure_risk_scaler.pkl")

print("\nFailure Risk Model Training Completed!")
