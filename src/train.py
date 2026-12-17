from datetime import date
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,roc_auc_score
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score,GridSearchCV,RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.data import OUT,read_orders,report

def matrix(d):
    z=pd.get_dummies(d,columns=['distance_band','segment'],dtype=int)
    return z.drop(columns=['order_id','customer_id','refund_requested','order_date','city','membership_level'],errors='ignore').astype(float)

def split():
    d=read_orders(OUT/'orders_model.csv')
    return train_test_split(matrix(d),d.refund_requested,test_size=.2,stratify=d.refund_requested,random_state=42)

def metrics(y,p,t=.5):
    pred=p>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    pr,rec,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return dict(TN=tn,FP=fp,FN=fn,TP=tp,precision=pr,recall=rec,F1=f)

def logistic(l1=0):
    return make_pipeline(StandardScaler(),LogisticRegression(solver='liblinear',l1_ratio=l1,C=1,random_state=42,max_iter=2000))

def table(rows):
    return pd.DataFrame(rows).to_markdown(floatfmt='.6f')

def train():
    x,z,y,w=split()
    counts=pd.DataFrame({'train':y.value_counts(),'test':w.value_counts()})
    body=f"""
## Stratified split
{counts.to_markdown()}

Always declining to flag gives {(w==0).mean():.3%} accuracy. The negative class dominates the sample. This rule misses every refund despite its high accuracy.
"""
    models={'Logistic':logistic()}
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    models.update(Forest=RandomForestClassifier(n_estimators=100,random_state=42,oob_score=True),XGB=XGBClassifier(n_estimators=100,random_state=42,n_jobs=1))
    scores={}
    for name,m in models.items():
        scores[name]=cross_val_score(m,x,y,cv=cv,scoring='roc_auc')
        m.fit(x,y)
    baseline=max(scores,key=lambda n:scores[n].mean())
