import os,re,math
from functools import lru_cache
import numpy as np
import pandas as pd
import joblib
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS,CountVectorizer,TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report,confusion_matrix,f1_score
import torch
from torch import nn
from src.data import read_tickets,report

stemmer=PorterStemmer()
def clean_text(s):
    s=re.sub(r'https?://\S+|www\.\S+|(?:\border\s+)?#?\bord\d+\b|[@#]\w+',' ',s.lower())
    return re.findall('[a-z]+',s)

def preprocess(s):
    return ' '.join(stemmer.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS)

@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    return SentenceTransformer(os.getenv('CARE_ENCODER','sentence-transformers/all-MiniLM-L6-v2'),device='cpu')

def embed(strings):
    v=encoder().encode(strings,show_progress_bar=False)
    assert v.shape==(len(strings),384)
    return v
