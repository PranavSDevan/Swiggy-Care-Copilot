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

def tfidf_manual(corpus,doc_index,term):
    docs=[d.split() if isinstance(d,str) else d for d in corpus]
    words=docs[doc_index]
    freq=sum(term in doc for doc in docs)
    return words.count(term)/len(words)*math.log(len(docs)/freq) if freq and words else 0.

def describe(t,docs):
    examples=t[['ticket_id','ticket_text']].head().copy()
    examples['clean']=examples.ticket_text.map(lambda s:' '.join(clean_text(s)))
    examples['stems']=docs[:5]
    body=f"""# Ticket routing
## Cleaning
{examples.to_markdown(index=False)}

Porter stemming merges useful variants cheaply without a part-of-speech model. Examples from the corpus (stem versus dictionary lemma) include delivery → deliveri versus delivery, quality → qualiti versus quality and arrived → arriv versus arrive. Stems can lose readability so the semantic model keeps unstemmed words.

## Representation
Exploration uses all tickets. Supervised vectorization is refitted on training text only.
"""
    for vec in [CountVectorizer(),TfidfVectorizer()]:
        a=vec.fit_transform(docs)
        body+=f"\n- {type(vec).__name__} vocabulary {a.shape[1]}, shape {a.shape}, zeros {100*(1-a.nnz/np.prod(a.shape)):.5f}%.\n"
    i=next(i for i,d in enumerate(docs) if 'refund' in d.split())
    words=docs[i].split()
    df=sum('refund' in d.split() for d in docs)
    top=sorted({w:tfidf_manual(docs,i,w) for w in words}.items(),key=lambda v:-v[1])[:5]
    return body+f"""
Manual weights use natural logs without smoothing or vector normalization. Ticket {t.ticket_id[i]} reads “{t.ticket_text[i]}”. Processed terms are `{docs[i]}`. For refund, TF = {words.count('refund')}/{len(words)}, IDF = ln({len(docs)}/{df}) = {math.log(len(docs)/df):.7f}. Product = {tfidf_manual(docs,i,'refund'):.7f}.

{pd.DataFrame(top,columns=['term','weight']).to_markdown(index=False,floatfmt='.7f')}

## Balance
{t.category.value_counts().to_frame().to_markdown()}
"""
