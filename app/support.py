"""Offline deterministic support fallback. No external services or credentials."""
import json,re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
REFUSAL="I don't have information about that. Please contact support."
LABELS=['delivery_delay','refund','wrong_item','payment_failure','food_quality','account']
KEYWORDS={'delivery_delay':['late','rider','waiting','delivery time'],'refund':['refund','money back','reimbursement'],'wrong_item':['wrong','missing','different dish','bag'],'payment_failure':['payment','debited','deducted','charged','card declined'],'food_quality':['stale','cold','hair','soggy','quality','smelled'],'account':['account','otp','log in','phone number','address']}
def classify_ticket(text,prompt='zero_shot'):
 scores={key:sum(token in text.lower() for token in terms) for key,terms in KEYWORDS.items()}
 return {'category':max(LABELS,key=lambda label:scores[label])}
class Retriever:
 def __init__(self):
  self.docs=json.load(open('data/help_center.json'));self.texts=[f"{d['doc_id']}: {d['text']}" for d in self.docs]
  self.vectorizer=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b');self.matrix=self.vectorizer.fit_transform(self.texts)
 def retrieve(self,question):
  sim=cosine_similarity(self.vectorizer.transform([question]),self.matrix)[0];order=np.argsort(-sim)
  return [(self.docs[i],float(sim[i])) for i in order]
_retriever=None
def get_retriever():
 global _retriever
 if _retriever is None:_retriever=Retriever()
 return _retriever
def answer(question,threshold=.25):
 hits=get_retriever().retrieve(question)
 if not hits or hits[0][1]<threshold:return {'answer':REFUSAL,'refused':True,'sources':[],'similarity':hits[0][1] if hits else 0.}
 return {'answer':hits[0][0]['text'],'refused':False,'sources':[hits[0][0]['doc_id']],'similarity':hits[0][1]}
