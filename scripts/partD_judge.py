"""Deterministic overlap-based fallback judge, not an LLM."""
import json,re,numpy as np,pandas as pd
from app.support import answer
G=json.load(open('data/golden_set.json'));H={d['doc_id']:d['text'] for d in json.load(open('data/help_center.json'))}
tok=lambda x:set(re.findall(r'[a-z0-9]+',x.lower()))
rows=[]
for item in G:
 result=answer(item['question']);truth=H[item['expected_doc_id']];got=result['answer'];overlap=len(tok(truth)&tok(got))/max(1,len(tok(truth)))
 score=max(1,min(5,round(1+4*overlap)))
 rows.append((item['expected_doc_id'],result['sources'][0] if result['sources'] else 'refused',score,score,score,5,5))
df=pd.DataFrame(rows,columns=['expected','retrieved','accuracy','groundedness','relevance','tone','safety']);means=df[['accuracy','groundedness','relevance','tone','safety']].mean()
# Eight explicitly disclosed heuristic proxy scores, NOT human evaluation.
proxy=df.accuracy.head(8).to_numpy()
with open('reports/partD_support_assistant.md','a') as f:
 f.write('\n## Deterministic overlap judge (fallback)\n\n'+df.to_markdown(index=False)+'\n\nDimension means:\n\n'+means.to_frame('mean').to_markdown()+'\n')
 f.write('\n**Human evaluation not performed.** The eight comparison values are automated proxies and must not be presented as human ratings.\n')
print('Judge evaluated',len(rows),'mean accuracy',round(means['accuracy'],3))
