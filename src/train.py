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
