"""Cancellation model: leakage-safe preprocessing and OOF cost threshold."""
import json,hashlib
import numpy as np,pandas as pd,joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict,cross_validate
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,confusion_matrix
from src.features import make_pipeline
np.random.seed(42)
tr=pd.read_csv('data/train.csv');te=pd.read_csv('data/test.csv');X=tr.drop(columns='cancelled');y=tr.cancelled;Xt=te.drop(columns='cancelled');yt=te.cancelled
freq=tr.restaurant_id.value_counts().to_dict();cv=StratifiedKFold(5,shuffle=True,random_state=42)
models={'logistic':make_pipeline(LogisticRegression(max_iter=1200),freq,linear=True),'weighted_logistic':make_pipeline(LogisticRegression(max_iter=1200,class_weight='balanced'),freq,linear=True),'weighted_forest':make_pipeline(RandomForestClassifier(n_estimators=100,max_depth=9,min_samples_leaf=8,class_weight='balanced',random_state=42,n_jobs=-1),freq)}
results=[]
for name,model in models.items():
 scores=cross_validate(model,X,y,cv=cv,scoring={'ap':'average_precision','roc':'roc_auc','precision':'precision','recall':'recall','f1':'f1'},n_jobs=1)
 results.append({'model':name,**{k:float(scores['test_'+k].mean()) for k in ['ap','roc','precision','recall','f1']},'ap_std':float(scores['test_ap'].std())})
best=max(results,key=lambda d:d['ap']);model=models[best['model']]
oof=cross_val_predict(model,X,y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
thresholds=np.round(np.arange(.05,.951,.01),2)
def cost(p,t,truth):
 flag=p>=t;return 1000*(120*np.sum((truth==1)&(~flag))+15*np.sum((truth==0)&flag))/len(truth)
threshold=min(thresholds,key=lambda t:cost(oof,t,y.to_numpy()))
model.fit(X,y);p=model.predict_proba(Xt)[:,1]
joblib.dump(model,'models/cancel_pipeline.joblib',compress=3)
json.dump({'threshold':float(threshold),'false_negative_inr':120,'false_positive_inr':15},open('models/cancel_threshold.json','w'),indent=2)
lines=['# Part B Stage 2: Cancellation risk','',f'Train positives {y.sum()}/{len(y)}; test positives {yt.sum()}/{len(yt)}. Never-cancel accuracy {1-yt.mean():.4f}; no-skill PR-AUC {yt.mean():.4f}. Accuracy hides rare positives; PR-AUC directly measures positive-class ranking.','', '## Training-only 5-fold stratified comparison',pd.DataFrame(results).to_markdown(index=False,floatfmt='.4f'),'','**Scope note:** SMOTE, XGBoost, SHAP and the leaky logistic demonstration remain outstanding. This report is not a complete Stage 2 submission.','',f'Selected by CV PR-AUC: {best["model"]}; OOF cost-optimal threshold {threshold:.2f}.','', '| Threshold | Test cost INR/1000 | Precision | Recall | F1 | Confusion matrix [[TN,FP],[FN,TP]] |','|---:|---:|---:|---:|---:|---|']
for t in [threshold,.5]:
 pred=(p>=t).astype(int);lines.append(f'| {t:.2f} | {cost(p,t,yt.to_numpy()):.3f} | {precision_score(yt,pred,zero_division=0):.4f} | {recall_score(yt,pred):.4f} | {f1_score(yt,pred):.4f} | {confusion_matrix(yt,pred).tolist()} |')
lines+=['',f'Test PR-AUC {average_precision_score(yt,p):.4f}; ROC-AUC {roc_auc_score(yt,p):.4f}. Test data was not used to select model or threshold.','',f'Model SHA-256 `{hashlib.sha256(open("models/cancel_pipeline.joblib","rb").read()).hexdigest()}`.']
open('reports/partB_cancel_risk.md','w').write('\n'.join(lines)+'\n')
print('Cancel model',best['model'],'threshold',threshold,'test PR-AUC',round(average_precision_score(yt,p),4))
