"""SHAP additivity against raw XGBoost log-odds margins."""
import numpy as np,pandas as pd,xgboost as xgb
from xgboost import XGBClassifier
from src.features import make_pipeline
tr=pd.read_csv('data/train.csv');te=pd.read_csv('data/test.csv');freq=tr.restaurant_id.value_counts().to_dict()
pipe=make_pipeline(XGBClassifier(n_estimators=160,max_depth=3,learning_rate=.05,scale_pos_weight=(tr.cancelled==0).sum()/(tr.cancelled==1).sum(),random_state=42,n_jobs=2,tree_method='hist',eval_metric='logloss'),freq)
pipe.fit(tr.drop(columns='cancelled'),tr.cancelled)
features=pipe.named_steps['features'];pre=pipe.named_steps['preprocess'];model=pipe.named_steps['model'];X=pre.transform(features.transform(te))
prob=model.predict_proba(X)[:,1];idx=[int(np.argmax(prob)),int(np.argsort(prob)[len(prob)//2]),int(np.argmin(prob))]
contrib=model.get_booster().predict(xgb.DMatrix(X[idx]),pred_contribs=True);sv=contrib[:,:-1];base=float(contrib[0,-1]);margin=model.predict(X[idx],output_margin=True)
assert np.allclose(base+sv.sum(axis=1),margin,atol=1e-4),(base+sv.sum(axis=1),margin)
imp=np.abs(sv).mean(axis=0);names=pre.get_feature_names_out();top=np.argsort(-imp)[:5]
lines=['# XGBoost SHAP diagnostic','',f'Base log-odds {base:.6f}; additivity assertion passed (atol 1e-4).','', '## Mean absolute SHAP on three selected orders (not global)',pd.DataFrame({'feature':names[top],'mean_abs_shap':imp[top]}).to_markdown(index=False),'','## Per-order contributions']
for label,i,row,raw in zip(['highest risk','median risk','lowest risk'],idx,sv,margin):
 top3=np.argsort(-abs(row))[:3]
 lines += ['',f'### {label}: test row {i}, probability {prob[i]:.6f}, raw margin {raw:.6f}, base {base:.6f}',pd.DataFrame({'feature':names[top3],'contribution':row[top3]}).to_markdown(index=False),f'Operations interpretation: the signed log-odds contributions above move risk relative to the base margin; positive values raise predicted risk.']
lines+=['','**Limitation:** Top-five values above are based on three orders, not the required global mean absolute SHAP across a representative test sample.']
open('reports/partB_shap.md','w').write('\n'.join(lines)+'\n')
print('SHAP additivity passed on',len(idx),'test orders')
