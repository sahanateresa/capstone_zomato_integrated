"""200 simulated API requests and log redaction audit."""
import pandas as pd,json
from fastapi.testclient import TestClient
from app.main import app
from mlops.monitoring import metrics
cols=['order_id','customer_id','restaurant_id','order_ts','city','items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used']
rows=pd.read_csv('data/test.csv').dropna(subset=['distance_km','prep_time_min','rider_load','weather']).head(100)
with TestClient(app) as client:
 for i in range(200):
  row=rows.iloc[i%len(rows)];body={k:(row[k].item() if hasattr(row[k],'item') else row[k]) for k in cols}
  response=client.post('/predict/eta' if i%2==0 else '/predict/cancel-risk',json=body);assert response.status_code==200,response.text
 print('Load test 200 requests:',metrics())
lines=open('logs/predictions.jsonl').read().splitlines();sample=lines[-20:]
assert all('order_id' not in line and 'customer_id' not in line and 'order_value_inr' not in line for line in sample)
with open('docs/verification_log.md','a') as f:
 f.write('\n## 200-request API simulation\n\n`'+str(metrics())+'`\n\nP99 captures tail latency that averages conceal.\n\n### Last 20 structured log lines\n\n```jsonl\n'+'\n'.join(sample)+'\n```\n')
print('Last 20 log lines verified free of request bodies and identifiers')
