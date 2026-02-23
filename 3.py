# ======================================
# IMPORT LIBRARY
# ======================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_curve,
    auc
)

# ======================================
# LOAD DATASET
# ======================================
df = pd.read_csv("hypertension_dataset.csv")

print("=== DATASET INFO ===")
print(df.info())

# ======================================
# ENCODE TARGET (High=1, Low=0)
# ======================================
df["Hypertension"] = df["Hypertension"].map({"Low": 0, "High": 1})

# ======================================
# ONE HOT ENCODING UNTUK KOLOM TEKS
# ======================================
df = pd.get_dummies(df, drop_first=True)

# ======================================
# PISAHKAN FITUR & TARGET
# ======================================
X = df.drop("Hypertension", axis=1)
y = df["Hypertension"]

# ======================================
# SPLIT DATA (80% TRAIN, 20% TEST)
# ======================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================================
# SCALING
# ======================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ======================================
# MODEL LOGISTIC REGRESSION
# ======================================
model = LogisticRegression(max_iter=3000)
model.fit(X_train, y_train)

# ======================================
# PREDIKSI
# ======================================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# ======================================
# EVALUASI
# ======================================
print("\n=== HASIL EVALUASI ===")
print("Accuracy  :", round(accuracy_score(y_test, y_pred), 4))
print("Precision :", round(precision_score(y_test, y_pred), 4))
print("Recall    :", round(recall_score(y_test, y_pred), 4))
print("F1-Score  :", round(f1_score(y_test, y_pred), 4))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

# ======================================
# CONFUSION MATRIX
# ======================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ======================================
# ROC CURVE & AUC
# ======================================
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label="AUC = %0.3f" % roc_auc)
plt.plot([0,1], [0,1], '--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.show()

# ======================================
# FEATURE IMPORTANCE
# ======================================
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
}).sort_values(by="Coefficient", ascending=False)

print("\n=== FEATURE IMPORTANCE (TOP 10) ===")
print(feature_importance.head(10))