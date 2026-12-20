import numpy as np,pandas as pd
from scipy.stats import ks_2samp
NUMERIC=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
def psi(a,b):
 a=np.asarray(a.dropna(),dtype=float);b=np.asarray(b.dropna(),dtype=float)
 edges=np.unique(np.quantile(a,np.linspace(0,1,11)))
 if len(edges)<3:return 0.,1
 edges[0]=-np.inf;edges[-1]=np.inf
 p=np.histogram(a,bins=edges)[0].astype(float);q=np.histogram(b,bins=edges)[0].astype(float)
 p=(p+1e-4)/(len(a)+len(p)*1e-4);q=(q+1e-4)/(len(b)+len(q)*1e-4)
 return float(np.sum((q-p)*np.log(q/p))),len(edges)-1
def compare(ref,current):
 rows=[]
 for col in NUMERIC:
  p,bins=psi(ref[col],current[col]);ks=ks_2samp(ref[col].dropna(),current[col].dropna())
  rows.append((col,bins,p,float(ks.statistic),float(ks.pvalue),'significant' if p>.2 else 'monitor' if p>=.1 else 'no drift'))
 cats=['clear','rain','heavy_rain','missing'];a=ref.weather.fillna('missing').value_counts(normalize=True).reindex(cats,fill_value=0).to_numpy()+1e-4;b=current.weather.fillna('missing').value_counts(normalize=True).reindex(cats,fill_value=0).to_numpy()+1e-4
 p=float(np.sum((b-a)*np.log(b/a)));rows.append(('weather',4,p,np.nan,np.nan,'significant' if p>.2 else 'monitor' if p>=.1 else 'no drift'))
 return pd.DataFrame(rows,columns=['feature','bins','PSI','KS','KS_p','status'])
