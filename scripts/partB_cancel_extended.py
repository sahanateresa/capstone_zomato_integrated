"""Additional cancellation experiments; no test-driven selection."""
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold,cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import average_precision_score
from sklearn.base import BaseEstimator,ClassifierMixin,clone
from xgboost import XGBClassifier
from src.features import make_pipeline
np.random.seed(42)
tr=pd.read_csv('data/train.csv');te=pd.read_csv('data/test.csv');X=tr.drop(columns='cancelled');y=tr.cancelled;Xt=te.drop(columns='cancelled');yt=te.cancelled
freq=tr.restaurant_id.value_counts().to_dict();cv=StratifiedKFold(5,shuffle=True,random_state=42)
# In-fold random minority oversampling fallback. This is NOT SMOTE; explicitly labelled.
class FoldOversampledLogistic(BaseEstimator,ClassifierMixin):
 def __init__(self,random_state=42):self.random_state=random_state
 def fit(self,X,y):
  y=np.asarray(y);rng=np.random.default_rng(self.random_state);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
  chosen=np.r_[neg,rng.choice(pos,len(neg),replace=True)]
  self.estimator_=LogisticRegression(max_iter=1200).fit(X[chosen],y[chosen]);self.classes_=self.estimator_.classes_;return self
 def predict_proba(self,X):return self.estimator_.predict_proba(X)
 def predict(self,X):return self.estimator_.predict(X)
models={'logistic':make_pipeline(LogisticRegression(max_iter=1200),freq,True),'weighted_logistic':make_pipeline(LogisticRegression(max_iter=1200,class_weight='balanced'),freq,True),'in_fold_random_oversample':make_pipeline(FoldOversampledLogistic(),freq,True),'weighted_random_forest':make_pipeline(RandomForestClassifier(n_estimators=100,max_depth=9,min_samples_leaf=8,class_weight='balanced',random_state=42,n_jobs=-1),freq),'xgboost':make_pipeline(XGBClassifier(n_estimators=160,max_depth=3,learning_rate=.05,scale_pos_weight=(y==0).sum()/(y==1).sum(),random_state=42,n_jobs=2,tree_method='hist',eval_metric='logloss'),freq)}
rows=[]
for name,model in models.items():
 scores=cross_validate(model,X,y,cv=cv,scoring={'precision':'precision','recall':'recall','f1':'f1','pr_auc':'average_precision','roc_auc':'roc_auc'},n_jobs=1)
 rows.append({'approach':name,**{k:float(scores['test_'+k].mean()) for k in ['precision','recall','f1','pr_auc','roc_auc']},'pr_auc_std':float(scores['test_pr_auc'].std())})
raw=make_pipeline(DecisionTreeClassifier(random_state=42),freq);pruned=make_pipeline(DecisionTreeClassifier(max_depth=4,min_samples_leaf=30,random_state=42),freq)
tree_rows=[]
for name,model in [('unpruned',raw),('pruned',pruned)]:
 model.fit(X,y);tree_rows.append((name,average_precision_score(y,model.predict_proba(X)[:,1]),average_precision_score(yt,model.predict_proba(Xt)[:,1])))
root=pruned.named_steps['model'].tree_.impurity[0];p=y.mean();gini=1-p*p-(1-p)**2;assert abs(root-gini)<1e-9
rules=export_text(pruned.named_steps['model'],feature_names=list(pruned.named_steps['preprocess'].get_feature_names_out()),max_depth=4)
lines=['# Part B Stage 2: Extended cancellation comparison','', 'Five approaches use identical stratified 5-fold CV (seed 42). The oversampling fallback is random minority duplication inside each training fold, not SMOTE; test and validation are never resampled.','',pd.DataFrame(rows).to_markdown(index=False,floatfmt='.5f'),'','## Decision-tree pruning',pd.DataFrame(tree_rows,columns=['tree','train_PR_AUC','test_PR_AUC']).to_markdown(index=False,floatfmt='.5f'),'',f'Root Gini by hand {gini:.9f}, sklearn {root:.9f}; assertion passed.','', '## Pruned rules','```text',rules,'```','', 'Model selection and cost threshold remain based on the separate `partB_cancel.py` training-only comparison; these extended test tree scores are diagnostic, not used to select the served model.','', '**Outstanding:** True SMOTE/ADASYN through imblearn pipeline and SHAP additivity against XGBoost raw margins.']
open('reports/partB_cancel_extended.md','w').write('\n'.join(lines)+'\n')
print('Extended cancel approaches',len(rows),'root Gini',round(gini,5),'best CV PR-AUC',max(round(r['pr_auc'],4) for r in rows))
