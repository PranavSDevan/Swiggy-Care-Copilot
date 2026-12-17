import json,re
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from src.data import RAW,OUT,report
from src.text import embed

def section_chunks(text):
    headers=list(re.finditer(r'^## (P\d\d) ',text,re.M))
    return [dict(id=m[1],text=text[m.start():headers[i+1].start() if i+1<len(headers) else len(text)].strip(),start=m.start(),policies=[m[1]]) for i,m in enumerate(headers)]

def fixed_chunks(text):
    sections=section_chunks(text)
    return [dict(id=f'F{i//200+1:02}',text=text[i:i+200],start=i,policies=[s['id'] for s in sections if s['start']<i+200 and s['start']+len(s['text'])>i]) for i in range(0,len(text),200)]

def cosine_sim(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den else 0.

def index(chunks):
    vec=embed([s['text'] for s in chunks])
    assert vec.shape[1]==384
    return [dict(s,vector=v.tolist()) for s,v in zip(chunks,vec)]

STORE=OUT/'policies.json'
@lru_cache(maxsize=1)
def sections():
    return json.loads(STORE.read_text(encoding='utf8'))

def words(s):
    return set(re.findall(r'\w+',s.lower()))-ENGLISH_STOP_WORDS

def rank(store,score,k):
    rows=[dict(id=s['id'],text=s['text'],policies=s['policies'],score=score(s)) for s in store]
    return sorted(rows,key=lambda r:-r['score'])[:k]

def retrieve(query,k=3,store=None):
    q=embed([query])[0]
    return rank(sections() if store is None else store,lambda s:cosine_sim(q,s['vector']),k)

def keyword(query,k=3):
    return rank(sections(),lambda s:len(words(query)&words(s['text'])),k)
QUESTIONS= ['My food reached after an hour, do I get anything for the wait?', 'How long until the money is back in my bank account after cancelling?', 'They forgot to include my raita', 'The biryani was stone cold and soggy when it arrived', 'Amount debited from my UPI but the order did not go through', 'Can I pay by cash for a 3000 rupee order?', 'I changed my mind right after placing the order, any charge?', 'Can I use two coupons together?', 'I got a new SIM and need to update my registered number', 'The app freezes whenever I open the cart', 'Do Gold members pay delivery fee on small orders?', 'Nobody solved my issue for three days, who do I talk to?']
OUTSIDE= ['What is the capital of Australia?', 'Recommend a good laptop under 60000 rupees', 'How do I invest in mutual funds?']
