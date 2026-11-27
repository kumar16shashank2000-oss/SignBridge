import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
#from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[2]
print(PROJECT_ROOT)

DATASET_PATH = PROJECT_ROOT / "dataset"/"raw"/"static_signs.csv"

df = pd.read_csv(DATASET_PATH)

print(df["label"].value_counts().sort_index())

#print("Dataset Shape:", df.shape)
#print(df.head())

feature_columns = [f"f{i}" for i in range (126)]

X = df[feature_columns].to_numpy(dtype= np.float32)

y = df["label"].to_numpy(dtype=int)

#print("Features shape:", X.shape)
#print("Labels shape:", y.shape)
#print("Unique labels:", np.unique(y))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify= y)

#print("Training Samples:", len(X_train))
#print("Testing smaples:", len(X_test))

#model= RandomForestClassifier(n_estimators=200, random_state= 42, class_weight="balanced")
model= ExtraTreesClassifier(n_estimators=200, random_state= 42, class_weight="balanced")

model.fit(X_train, y_train)

print("Model training complete")

y_pred = model.predict(X_test)

accuracy= accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

#MODEL_PATH = PROJECT_ROOT/"models"/"static_sign_classifier.joblib"
MODEL_PATH = PROJECT_ROOT / "models" / "static_sign_extratrees.joblib"

joblib.dump(model,MODEL_PATH)
print("Model saved successfully.")