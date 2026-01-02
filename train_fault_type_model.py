# =========================================
# Fault Type Prediction Model
# BE Final Year Project
# =========================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------------------
# 1. Load Dataset
# -----------------------------------------
print("Loading dataset...")
df = pd.read_excel("Motor_Dataset.xlsx")
print("Dataset loaded successfully")

# -----------------------------------------
# 2. Use ONLY Faulty Motors
# -----------------------------------------
df_faulty = df[df["Motor_Health"] == "Faulty"]

# Remove rows with 'Healthy' fault label
df_faulty = df_faulty[df_faulty["Fault_Type"] != "Healthy"]

print("Faulty motor records:", len(df_faulty))

# -----------------------------------------
# 3. Select Features and Target
# -----------------------------------------
X = df_faulty.drop(columns=[
    "Motor_Health",
    "Fault_Type",
    "Failure_Risk (%)",
    "Maintenance_Action",
    "Efficiency (%)"
])

y = df_faulty["Fault_Type"]

# -----------------------------------------
# 4. Encode Target Labels
# -----------------------------------------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# -----------------------------------------
# 5. Train-Test Split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# -----------------------------------------
# 6. Feature Scaling
# -----------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------
# 7. Train Multi-Class Logistic Regression
# -----------------------------------------
print("Training Fault Type model...")

model = LogisticRegression(
    max_iter=2000,
    multi_class="ovr"
)

model.fit(X_train_scaled, y_train)

# -----------------------------------------
# 8. Predictions
# -----------------------------------------
y_pred = model.predict(X_test_scaled)

# -----------------------------------------
# 9. Evaluation
# -----------------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# -----------------------------------------
# 10. Confusion Matrix (GRAPH)
# -----------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Fault Type Prediction")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# -----------------------------------------
# 11. Save Model Files
# -----------------------------------------
joblib.dump(model, "fault_type_model.pkl")
joblib.dump(scaler, "fault_type_scaler.pkl")
joblib.dump(label_encoder, "fault_type_label_encoder.pkl")

print("\nFault Type Model saved successfully!")
print("Files created:")
print("- fault_type_model.pkl")
print("- fault_type_scaler.pkl")
print("- fault_type_label_encoder.pkl")

print("\nFault Type Model Training Completed!")
