import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ===============================
# CREATE PROJECT FOLDERS
# ===============================

os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ===============================
# LOAD DATASET
# ===============================

print("=" * 60)
print("IRIS FLOWER CLASSIFICATION PROJECT")
print("=" * 60)

data_path = os.path.join("data", "Iris.csv")

if not os.path.exists(data_path):
    data_path = "Iris.csv"

df = pd.read_csv(data_path)

print("\nDataset Loaded Successfully!\n")

# ===============================
# DATASET OVERVIEW
# ===============================

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print(df.head())

# ===============================
# DATASET SHAPE
# ===============================

print("\nDataset Shape:")
print(df.shape)

# ===============================
# DATASET INFO
# ===============================

print("\nDataset Information:\n")
print(df.info())

# ===============================
# STATISTICAL SUMMARY
# ===============================

print("\nStatistical Summary:\n")
print(df.describe())

# ===============================
# MISSING VALUES
# ===============================

print("\nMissing Values:\n")
print(df.isnull().sum())

# ===============================
# REMOVE ID COLUMN
# ===============================

if "Id" in df.columns:
    df.drop("Id", axis=1, inplace=True)

# ===============================
# GRAPH 1
# Species Distribution
# ===============================

plt.figure(figsize=(7,5))

sns.countplot(
    x="Species",
    data=df,
    palette="Set2"
)

plt.title("Species Distribution")
plt.xlabel("Species")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig(
    "images/species_distribution.png",
    dpi=300
)

plt.close()

print("\nGraph Saved : species_distribution.png")

# ===============================
# GRAPH 2
# Correlation Heatmap
# ===============================

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8,6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "images/correlation_heatmap.png",
    dpi=300
)

plt.close()

print("Graph Saved : correlation_heatmap.png")

# ===============================
# GRAPH 3
# Pair Plot
# ===============================

pair = sns.pairplot(
    df,
    hue="Species"
)

pair.savefig(
    "images/pairplot.png",
    dpi=300
)

plt.close()

print("Graph Saved : pairplot.png")

# ===============================
# PREPARE FEATURES
# ===============================

X = df.drop("Species", axis=1)

y = df["Species"]

encoder = LabelEncoder()

y = encoder.fit_transform(y)

print("\nData Preprocessing Completed.")

# ===============================
# TRAIN TEST SPLIT
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Train/Test Split Completed.")


# ===============================
# TRAIN RANDOM FOREST MODEL
# ===============================

print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

# ===============================
# MODEL PREDICTIONS
# ===============================

y_pred = model.predict(X_test)

# ===============================
# MODEL EVALUATION
# ===============================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)
recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)
f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    )
)

# ===============================
# GRAPH 4
# CONFUSION MATRIX
# ===============================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "images/confusion_matrix.png",
    dpi=300
)

plt.close()

print("Graph Saved : confusion_matrix.png")

# ===============================
# GRAPH 5
# FEATURE IMPORTANCE
# ===============================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8,5))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig(
    "images/feature_importance.png",
    dpi=300
)

plt.close()

print("Graph Saved : feature_importance.png")

# ===============================
# SAMPLE PREDICTION
# ===============================

print("\n" + "=" * 60)
print("SAMPLE PREDICTION")
print("=" * 60)

sample = pd.DataFrame([{
    "SepalLengthCm": 5.1,
    "SepalWidthCm": 3.5,
    "PetalLengthCm": 1.4,
    "PetalWidthCm": 0.2
}])

prediction = model.predict(sample)

predicted_species = encoder.inverse_transform(prediction)

print("Sample Flower Features")

print(sample)

print(f"\nPredicted Species : {predicted_species[0]}")

# ===============================
# SAVE MODEL
# ===============================

joblib.dump(
    model,
    "models/iris_classifier.pkl"
)

print("\nModel Saved Successfully!")

print("Location : models/iris_classifier.pkl")

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)




