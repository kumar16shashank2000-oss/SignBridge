import pandas as pd
import numpy as np
import time
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

df = pd.read_csv('dataset/raw/static_signs.csv')
X = df[[f'f{i}' for i in range(126)]].to_numpy(dtype=np.float32)
y = df['label'].to_numpy(dtype=int)

models = {
    'ExtraTrees (Baseline)': ExtraTreesClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    'SVM (RBF, C=10)': SVC(kernel='rbf', C=10.0, probability=True, random_state=42, class_weight='balanced'),
    'SVM (RBF, C=1.0)': SVC(kernel='rbf', C=1.0, probability=True, random_state=42, class_weight='balanced'),
    'KNN (k=5, distance)': KNeighborsClassifier(n_neighbors=5, weights='distance'),
    'MLP (128, 64)': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"=== 5-FOLD STRATIFIED CROSS-VALIDATION (Dataset N={len(y)}) ===\n")
header = f"{'Model':<24} | {'Mean Acc':<9} | {'Std Acc':<8} | {'F1 Macro':<9} | {'Fit Time (s)':<12} | {'Infer Time / 1k (ms)':<20}"
print(header)
print('-' * len(header))

results = {}
for name, model in models.items():
    scoring = ['accuracy', 'f1_macro']
    cv_res = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    
    # Latency
    model.fit(X, y)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = model.predict(X[:10])
    elapsed_ms = (time.perf_counter() - t0) * 1000 / (100 * 10) * 1000  # ms per 1000 samples
    
    mean_acc = cv_res['test_accuracy'].mean() * 100
    std_acc = cv_res['test_accuracy'].std() * 100
    mean_f1 = cv_res['test_f1_macro'].mean() * 100
    fit_time = cv_res['fit_time'].mean()
    
    print(f"{name:<24} | {mean_acc:6.2f}%   | ±{std_acc:4.2f}%  | {mean_f1:6.2f}%   | {fit_time:8.4f}s    | {elapsed_ms:8.2f} ms")
    results[name] = (mean_acc, std_acc, mean_f1, elapsed_ms)

# Detailed analysis of SVM vs ExtraTrees
print("\n=== DETAILED ANALYSIS: ExtraTrees vs SVM (RBF, C=10) ===")
for test_name in ['ExtraTrees (Baseline)', 'SVM (RBF, C=10)']:
    m = models[test_name]
    preds = cross_val_predict(m, X, y, cv=cv, n_jobs=-1)
    print(f"\n--- Classification Report: {test_name} ---")
    print(classification_report(y, preds, digits=3))
