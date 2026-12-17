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
    searches={
      'GridRF':GridSearchCV(models['Forest'],dict(max_depth=[4,8,14],min_samples_leaf=[1,5,15]),cv=cv,scoring='roc_auc',n_jobs=2),
      'RandomXGB':RandomizedSearchCV(models['XGB'],dict(max_depth=[2,3,5],learning_rate=[.03,.08,.15],subsample=[.7,1.],n_estimators=[60,120]),n_iter=10,random_state=42,cv=cv,scoring='roc_auc',n_jobs=2)}
    body+='\n## Search\nROC AUC measures how often a positive outranks a negative without rewarding a constant majority prediction. Both searches use the same five stratified training folds.\n'
    for name,s in searches.items():
        s.fit(x,y)
        models[name]=s.best_estimator_
        scores[name]=np.array([s.cv_results_[f'split{i}_test_score'][s.best_index_] for i in range(5)])
        body+=f"\n- {name} evaluated {len(s.cv_results_['params'])} combinations. Best parameters `{s.best_params_}`, CV AUC {s.best_score_:.6f}.\n"
    champ=max(scores,key=lambda n:scores[n].mean())
    rows={}
    for name,m in models.items():
        p=m.predict_proba(z)[:,1]
        tr=roc_auc_score(y,m.predict_proba(x)[:,1])
        gap=tr-scores[name].mean()
        rows[name]=dict(**metrics(w,p),AUC=roc_auc_score(w,p),train_AUC=tr,CV=scores[name].mean(),SD=scores[name].std(),gap=gap,overfit='likely' if gap>.05 else 'limited')
    body+=f"""
## Test metrics at 0.50 and training diagnostics
{pd.DataFrame(rows).T.to_markdown(floatfmt='.6f')}

Each row includes the full confusion matrix in actual-negative then actual-positive order (TN, FP / FN, TP). Gap is training minus mean CV AUC. Above 0.05 is a descriptive warning, not a statistical test. Best untuned model = {baseline}. Champion = {champ}, selected across all five candidates by mean CV AUC alone.

## Cost of decisions
"""
    p=models[champ].predict_proba(z)[:,1]
    costs={}
    for t in [.2,.3,.4,.5]:
        a=metrics(w,p,t)
        costs[t]=dict(**a,INR=15*a['FP']+120*a['FN'])
    best=min(costs,key=lambda t:costs[t]['INR'])
    body+=pd.DataFrame(costs).T.to_markdown(floatfmt='.5f')+f"""

At INR 15 per false alarm and INR 120 per miss, choose {best}. Choosing on this holdout makes the minimum cost optimistic and requires independent validation.
"""
    print(body,flush=True)
    joblib.dump((models,rows,baseline,champ,body,best),'/tmp/trial.pkl')
if __name__=='__main__':
    train()
