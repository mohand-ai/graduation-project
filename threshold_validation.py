"""Exploratory threshold selection using training-only out-of-fold scores."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_recall_curve, confusion_matrix, precision_score, recall_score, f1_score
from model_training import ROOT, FEATURES

def main():
    out = ROOT / "results"
    meta = json.loads((out / "metadata.json").read_text())
    df = pd.read_csv(ROOT / "data/cleaned_dataset.csv")
    X = df[FEATURES].copy()
    X = X.mask(X.abs() < 1e-70, 0)
    Xtr, Xte, ytr, yte = train_test_split(X, df.Depression_Target.astype(int), test_size=.2, random_state=42, stratify=df.Depression_Target)
    pipe = joblib.load(out / "depression_pipeline.joblib")
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:,1]
    precision, recall, thresholds = precision_recall_curve(ytr, scores)
    # Illustrative research operating point, not a clinical recommendation.
    eligible = np.flatnonzero(recall[:-1] >= .80)
    i = eligible[np.argmax(precision[:-1][eligible])]
    threshold = float(thresholds[i])
    result = {"threshold":threshold, "oof_precision":float(precision[i]), "oof_recall":float(recall[i]), "criterion":"maximize OOF precision subject to recall >= 0.80", "limitation":"Exploratory: model selection used the same CV folds; prior test results were already inspected. Independent validation required."}
    (out / "threshold_validation.json").write_text(json.dumps(result, indent=2))
    meta["research_threshold"] = threshold
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(result)

if __name__ == "__main__":
    main()
