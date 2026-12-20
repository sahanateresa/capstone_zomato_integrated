import json,pandas as pd,numpy as np,joblib
files=['restaurants.csv','customers.csv','orders.csv','anomaly_truth.csv','interactions.csv','tickets.csv']
direct={'order_id','customer_id','restaurant_id','user_id','ticket_id','doc_id'};quasi={'city','order_ts','text','question'}
rows=[]
for file in files:
 for col in pd.read_csv('data/'+file,nrows=0).columns:
  kind='direct identifier' if col in direct else 'quasi-identifier' if col in quasi else 'non-identifying synthetic field'
  rows.append((file,col,kind,'do not log' if kind!='non-identifying synthetic field' else 'aggregate only'))
for file in ['help_center.json','golden_set.json']:
 for col in json.load(open('data/'+file))[0]:
  kind='direct identifier' if col in direct else 'quasi-identifier' if col in quasi else 'non-identifying synthetic field'
  rows.append((file,col,kind,'do not log' if kind!='non-identifying synthetic field' else 'aggregate only'))
te=pd.read_csv('data/test.csv');model=joblib.load('models/cancel_pipeline.joblib');p=model.predict_proba(te)[:,1];t=json.load(open('models/cancel_threshold.json'))['threshold']
bands=[('low: no action',p<t/2),('medium: automated confirmation',(p>=t/2)&(p<t)),('high: human call',p>=t)]
volumes=[(name,int(mask.sum()),1000*mask.mean()) for name,mask in bands]
with open('reports/partE_serving_and_responsible_ai.md','a') as f:
 f.write('\n## Full synthetic-field privacy inventory\n\n'+pd.DataFrame(rows,columns=['file','column','classification','logging decision']).to_markdown(index=False)+'\n')
 f.write('\n## Human oversight: measured band volumes\n\n'+pd.DataFrame(volumes,columns=['band','test orders','expected per 1000']).to_markdown(index=False,floatfmt='.2f')+'\n')
 f.write('\nA false negative costs INR 120; a false positive costs INR 15. Band actions require measured intervention efficacy before assigning a cost saving. Pseudonymisation preserves a linkable substitute identifier; anonymisation removes reasonable re-identification.\n')
print('Privacy inventory rows',len(rows),'oversight bands',len(volumes))
