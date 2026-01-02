# =========================================
# Motor Health Prediction - Logistic Regression
# BE Final Year Project
# =========================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

# -----------------------------------------
# 1. Load Dataset
# -----------------------------------------
print("Loading dataset...")
df = pd.read_excel("Motor_Dataset.xlsx")
print("Dataset loaded successfully\n")

# -----------------------------------------
# 2. Select Features and Target
# -----------------------------------------
X = df.drop(columns=[
    "Motor_Health",
    "Fault_Type",
    "Failure_Risk (%)",
    "Maintenance_Action",
    "Efficiency (%)"
])

y = df["Motor_Health"]

# -----------------------------------------
# 3. Encode Target (Healthy=0, Faulty=1)
# -----------------------------------------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# -----------------------------------------
# 4. Train-Test Split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# -----------------------------------------
# 5. Feature Scaling
# -----------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------
# 6. Train Logistic Regression Model
# -----------------------------------------
print("Training Logistic Regression model...")

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# -----------------------------------------
# 7. Predictions
# -----------------------------------------
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# -----------------------------------------
# 8. Evaluation Metrics
# -----------------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------------------
# 9. Confusion Matrix (GRAPH)
# -----------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy", "Faulty"],
    yticklabels=["Healthy", "Faulty"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Motor Health")
plt.show()

# -----------------------------------------
# 10. ROC Curve (GRAPH)
# -----------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label="AUC = %.2f" % roc_auc)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Motor Health Prediction")
plt.legend()
plt.show()

# -----------------------------------------
# 11. Save Model Files
# -----------------------------------------
joblib.dump(model, "motor_health_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\nModel saved successfully!")
print("Files created:")
print("- motor_health_model.pkl")
print("- scaler.pkl")
print("- label_encoder.pkl")

print("\nMotor Health Model Training Completed!")
