import json, os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, classification_report, hamming_loss
from sklearn.base import clone
from config import DATA_PATH, NUMERIC_FEATURES, CATEGORICAL_FEATURES, RISK_TAGS, TEST_SIZE, RANDOM_STATE
from src.data import load_dataset
from src.pipeline import model_definitions, make_model

def main():
    os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
    df=load_dataset(DATA_PATH)
    features=NUMERIC_FEATURES+CATEGORICAL_FEATURES
    missing=[c for c in features if c not in df.columns]
    if missing: raise ValueError(f"Dataset is missing expected feature columns: {missing}")
    X=df[features].copy(); y=df[RISK_TAGS].astype(int)
    if any(y[c].nunique()<2 for c in RISK_TAGS):
        warnings.warn("At least one target contains only one class; metrics/model training may be limited.")
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=TEST_SIZE,random_state=RANDOM_STATE)
    rows=[]; best=None; best_score=-1
    for name, estimator in model_definitions().items():
        model=make_model(estimator); model.fit(X_train,y_train)
        pred=model.predict(X_test)
        score=f1_score(y_test,pred,average="macro",zero_division=0)
        rows.append({"model":name,"macro_f1":score,"micro_f1":f1_score(y_test,pred,average="micro",zero_division=0),"macro_precision":precision_score(y_test,pred,average="macro",zero_division=0),"macro_recall":recall_score(y_test,pred,average="macro",zero_division=0),"subset_accuracy":accuracy_score(y_test,pred),"hamming_loss":hamming_loss(y_test,pred)})
        with open(f"models/{name.lower().replace(' ','_').replace('-','')}.pkl","wb") as f:
            import pickle; pickle.dump(model,f)
        if score>best_score: best_score=score; best=(name,model,pred)
        print(f"{name}: macro-F1={score:.4f}")
    results=pd.DataFrame(rows).sort_values("macro_f1",ascending=False)
    results.to_csv("reports/model_comparison.csv",index=False)
    best_name,best_model,best_pred=best
    import pickle
    with open("models/best_model.pkl","wb") as f: pickle.dump(best_model,f)
    with open("models/metadata.json","w") as f: json.dump({"best_model":best_name,"features":features,"targets":RISK_TAGS},f,indent=2)
    report=classification_report(y_test,best_pred,target_names=RISK_TAGS,zero_division=0,output_dict=True)
    with open("reports/best_model_classification_report.json","w") as f: json.dump(report,f,indent=2)
    pd.DataFrame(best_pred,columns=RISK_TAGS).to_csv("reports/test_predictions.csv",index=False)
    print("\nModel comparison:\n",results.to_string(index=False)); print("Best model:",best_name)
if __name__=="__main__": main()
