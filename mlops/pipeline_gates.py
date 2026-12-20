import sys,joblib,numpy as np,pandas as pd
from sklearn.metrics import mean_squared_error,average_precision_score
from src.features import NUMERIC,CATEGORICAL

def gates(inject_failure=False):
 tr=pd.read_csv('data/train.csv');te=pd.read_csv('data/test.csv');eta=joblib.load('models/eta_pipeline.joblib');cancel=joblib.load('models/cancel_pipeline.joblib')
 if inject_failure:tr['items']=1
 transformed=eta.named_steps['preprocess'].transform(eta.named_steps['features'].transform(tr))
 reasons=[]
 if np.isnan(transformed).any():reasons.append('missing after preprocessing')
 if transformed.shape[1]!=len(eta.named_steps['preprocess'].get_feature_names_out()):reasons.append('feature count mismatch')
 if any(tr[c].nunique(dropna=True)<=1 for c in NUMERIC if c in tr):reasons.append('constant numeric feature')
 if not set(tr.cancelled.unique())=={0,1}:reasons.append('invalid binary target')
 if tr.cancelled.mean()<.05:reasons.append('minority share below configurable 5%')
 baseline=np.sqrt(mean_squared_error(te.delivery_time_min,np.full(len(te),tr.delivery_time_min.mean())))
 pred=eta.predict(te);prob=cancel.predict_proba(te)[:,1]
 if np.sqrt(mean_squared_error(te.delivery_time_min,pred))>.7*baseline:reasons.append('ETA RMSE improvement below 30%')
 if average_precision_score(te.cancelled,prob)<2*te.cancelled.mean():reasons.append('cancel PR-AUC below 2x prevalence')
 if not np.isfinite(prob).all():reasons.append('non-finite probability')
 if not (pred>0).all():reasons.append('non-positive ETA')
 if not set((prob>=.5).astype(int)).issubset({0,1}):reasons.append('invalid output label')
 print('FAIL: '+', '.join(reasons) if reasons else 'PASS: all implemented gates')
 return not reasons
if __name__=='__main__':sys.exit(0 if gates('--inject-constant' in sys.argv) else 1)
