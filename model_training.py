"""Research-only prediction of PHQ-9 >= 10 from NHANES features."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
 recall_score, f1_score, average_precision_score, roc_auc_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent
NUM = ["Age","Income_Poverty_Ratio","Weekday_Sleep_Hours","Weekend_Sleep_Hours"]
CAT = ["Gender","Ethnicity","Education","Marital_Status","Snorting_or_Stopped_Breathing",
       "Trouble_Sleeping","Daytime_Sleepiness","Snoring_Frequency"]
FEATURES = NUM + CAT

def preprocess():
    return ColumnTransformer([
        ("numeric", Pipeline([("impute",SimpleImputer(strategy="median")),
                              ("scale",StandardScaler())]), NUM),
        ("categorical", Pipeline([("impute",SimpleImputer(strategy="constant",fill_value=-1)),
                                  ("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]), CAT)
    ])

def main():
    df = pd.read_csv(ROOT/"data"/"cleaned_dataset.csv")
    assert df.SEQN.is_unique
    assert df.PHQ9_Score.between(0,27).all()
    assert (df.Depression_Target == (df.PHQ9_Score >= 10).astype(int)).all()
    X = df[FEATURES].copy()
    # Deterministic correction of tiny SAS representations of zero.
    X = X.mask(X.abs() < 1e-70, 0)
    y = df.Depression_Target.astype(int)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100,max_depth=2,random_state=42)
    }
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    rows=[]; fitted={}
    for name,model in models.items():
        pipe=Pipeline([("preprocess",preprocess()),("model",model)])
        scores=cross_validate(pipe,Xtr,ytr,cv=cv,scoring=["average_precision","roc_auc"],n_jobs=1)
        pipe.fit(Xtr,ytr)
        fitted[name]=pipe
        rows.append({"model":name,"cv_ap":scores["test_average_precision"].mean(),
                     "cv_ap_sd":scores["test_average_precision"].std(),
                     "cv_roc_auc":scores["test_roc_auc"].mean()})
    selected=max((r for r in rows if r["model"]!="Baseline"),key=lambda r:r["cv_ap"])["model"]
    # Selection is fixed before held-out evaluation.
    for row in rows:
        pipe=fitted[row["model"]]
        pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
        tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
        row.update(accuracy=accuracy_score(yte,pred),balanced_accuracy=balanced_accuracy_score(yte,pred),
                   precision=precision_score(yte,pred,zero_division=0),recall=recall_score(yte,pred),
                   f1=f1_score(yte,pred),test_ap=average_precision_score(yte,prob),
                   test_roc_auc=roc_auc_score(yte,prob),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    out=ROOT/"results";out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"model_comparison.csv",index=False)
    joblib.dump(fitted[selected],out/"depression_pipeline.joblib")
    metadata={"selected_model":selected,"selection_metric":"5-fold training CV average precision",
              "features":FEATURES,"train_n":len(Xtr),"test_n":len(Xte),"sklearn_version":sklearn.__version__,
              "target":"PHQ-9 >= 10; not clinical diagnosis","threshold":0.5,
              "test_positive":int(yte.sum()),"train_positive":int(ytr.sum())}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("Selected:",selected)

if __name__=="__main__":
    main()
