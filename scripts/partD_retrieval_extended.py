"""Four offline retrieval rankings; TF-IDF substitutes for dense, reranker fallback unchanged."""
import json,re,math
import numpy as np,pandas as pd
from app.support import get_retriever
r=get_retriever();docs=r.texts;gold=json.load(open('data/golden_set.json'))
tokenize=lambda text:re.findall(r'[a-z0-9]+',text.lower())
tokens=[tokenize(d) for d in docs];length=np.array([len(t) for t in tokens]);avglen=length.mean();N=len(tokens)
df={t:sum(t in doc for doc in tokens) for doc in tokens for t in doc}
def bm25(q):
 out=np.zeros(N)
 for term in tokenize(q):
  if term not in df:continue
  idf=math.log(1+(N-df[term]+.5)/(df[term]+.5))
  for i,doc in enumerate(tokens):
   f=doc.count(term)
   if f:out[i]+=idf*f*2.2/(f+1.2*(.25+.75*length[i]/avglen))
 return [int(i) for i in np.argsort(-out) if out[i]>0][:10]
def dense(q):
 scores=r.retrieve(q);return [next(i for i,d in enumerate(r.docs) if d['doc_id']==item['doc_id']) for item,_ in scores[:10]]
def hybrid(q):
 d=dense(q);b=bm25(q);scores={i:1/(60+rank) for rank,i in enumerate(d,1)}
 for rank,i in enumerate(b,1):scores[i]=scores.get(i,0)+1/(60+rank)
 return sorted(scores,key=lambda i:(-scores[i],i))[:10]
rows=[]
for item in gold:
 q=item['question'];expected=item['expected_doc_id'];rankings=[dense(q),bm25(q),hybrid(q),hybrid(q)]
 ranks=[]
 for ranking in rankings:
  ids=[r.docs[i]['doc_id'] for i in ranking];rnk=ids.index(expected)+1 if expected in ids else None;ranks.append(rnk)
 rows.append((expected,*ranks))
rank_df=pd.DataFrame(rows,columns=['expected','TFIDF_cosine','BM25','RRF','RRF_no_cross_encoder'])
metrics=[]
for col in rank_df.columns[1:]:
 values=rank_df[col];metrics.append((col,float((values<=3).mean()),float((1/values).fillna(0).mean())))
lines=['# Part D: Four retrieval strategies (offline fallback)','', 'Indexed strings contain doc_id and policy text. Dense stand-in is TF-IDF cosine, not a sentence embedding. BM25 uses alphanumeric tokenisation, k1=1.2, b=0.75. RRF k=60, top ten per ranker. No cross-encoder is installed, so row d intentionally equals row c.','',rank_df.fillna('miss').to_markdown(index=False),'','## Hit@3 and MRR',pd.DataFrame(metrics,columns=['retriever','hit@3','MRR']).to_markdown(index=False,floatfmt='.4f'),'','## Failure analysis']
weak=rank_df[(rank_df.TFIDF_cosine>3)|(rank_df.BM25>3)].head(2)
if len(weak)<2:weak=rank_df.sort_values('TFIDF_cosine',ascending=False).head(2)
for _,row in weak.iterrows():
 lines.append(f'- {row.expected}: TF-IDF rank {row.TFIDF_cosine}; BM25 rank {row.BM25}; hybrid rank {row.RRF}. Short paraphrases and missing exact lexical matches can cause vocabulary mismatch. An alias map or query rewriting may help.')
open('reports/partD_retrieval_extended.md','w').write('\n'.join(lines)+'\n')
print('Retrieval four rows evaluated, RRF hit@3',round(metrics[2][1],4))
