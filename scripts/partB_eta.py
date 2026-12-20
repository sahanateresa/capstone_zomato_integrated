"""Part B Stage 1. Run from repository root: PYTHONPATH=. python scripts/partB_eta.py"""
import hashlib, json, os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,KFold,cross_val_score,GridSearchCV,RandomizedSearchCV
from sklearn.base import clone
from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from xgboost import XGBRegressor
from src.features import make_pipeline,NUMERIC,CATEGORICAL,EXCLUDED
import joblib
warnings.filterwarnings('ignore',category=FutureWarning)
SEED=42
np.random.seed(SEED)
train=pd.read_csv('data/train.csv');test=pd.read_csv('data/test.csv')
y=train.delivery_time_min; yt=test.delivery_time_min
X=train.drop(columns=['delivery_time_min']); Xt=test.drop(columns=['delivery_time_min'])
freq=train.restaurant_id.value_counts().to_dict()
xa,xv,ya,yv=train_test_split(X,y,test_size=.2,random_state=SEED)
cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
rmse=lambda truth,pred:float(np.sqrt(mean_squared_error(truth,pred)))
cvscore=lambda pipe:-cross_val_score(pipe,X,y,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
rows=[]; tables=[]
version=hashlib.sha256(open('data/train.csv','rb').read()).hexdigest()

def record(name,pipe,params=None,cv_scores=None,note=''):
    if cv_scores is None: cv_scores=cvscore(pipe)
    fitted=clone(pipe).fit(xa,ya)
    val=rmse(yv,fitted.predict(xv))
    rows.append({'run_id':f'R{len(rows)+1:03d}','model':name,'data_version':version,
                 'params_json':json.dumps(params or {},sort_keys=True,default=str),
                 'cv_rmse_mean':float(np.mean(cv_scores)),'cv_rmse_std':float(np.std(cv_scores)),
                 'val_rmse':val,'test_rmse':np.nan,'test_mae':np.nan,'test_r2':np.nan,'notes':note})
    return val

linear=make_pipeline(LinearRegression(),freq,linear=True)
linear.fit(X,y)
pre=linear.named_steps['preprocess']; matrix=pre.transform(linear.named_steps['features'].transform(X))
rank=np.linalg.matrix_rank(np.column_stack([np.ones(len(matrix)),matrix]))
assert rank==matrix.shape[1]+1,(rank,matrix.shape[1]+1)
record('LinearRegression',linear)
coef=pd.Series(linear.named_steps['model'].coef_,index=pre.get_feature_names_out()).sort_values(key=abs,ascending=False).head(3)
kt=[]
for k in range(3,32,2):
    pipe=make_pipeline(KNeighborsRegressor(n_neighbors=k),freq)
    scores=cvscore(pipe);kt.append((k,float(scores.mean())))
    record('KNN',pipe,{'n_neighbors':k},scores)
reg=[]
for model_name,model_cls in [('Ridge',Ridge),('Lasso',Lasso),('ElasticNet',ElasticNet)]:
    for alpha in np.logspace(-3,2,8):
        kwargs={'alpha':float(alpha),'max_iter':12000} if model_name!='Ridge' else {'alpha':float(alpha)}
        pipe=make_pipeline(model_cls(**kwargs),freq,linear=True)
        scores=cvscore(pipe)
        reg.append((model_name,float(alpha),float(scores.mean())))
        record(model_name,pipe,kwargs,scores)
reg_df=pd.DataFrame(reg,columns=['model','alpha','cv_rmse'])
chosen_regularized={}
for name in ['Ridge','Lasso','ElasticNet']:
    row=reg_df[reg_df.model==name].sort_values('cv_rmse').iloc[0]
    cls={'Ridge':Ridge,'Lasso':Lasso,'ElasticNet':ElasticNet}[name]
    kw={'alpha':float(row.alpha)}
    if name!='Ridge':kw['max_iter']=12000
    chosen_regularized[name]=make_pipeline(cls(**kw),freq,linear=True)
lasso=chosen_regularized['Lasso'].fit(X,y)
zero_features=lasso.named_steps['preprocess'].get_feature_names_out()[np.isclose(lasso.named_steps['model'].coef_,0,atol=1e-12)]
rf=make_pipeline(RandomForestRegressor(n_estimators=100,max_depth=12,min_samples_leaf=8,oob_score=True,bootstrap=True,n_jobs=-1,random_state=SEED),freq)
rf.fit(xa,ya)
rf_oob=rf.named_steps['model'].oob_score_;rf_val=r2_score(yv,rf.predict(xv))
rf_full=clone(rf).fit(X,y)
impurity=pd.Series(rf_full.named_steps['model'].feature_importances_,index=rf_full.named_steps['preprocess'].get_feature_names_out()).nlargest(5)
perm=permutation_importance(rf_full,X,y,n_repeats=3,random_state=SEED,scoring='neg_root_mean_squared_error',n_jobs=1)
perm_top=pd.Series(perm.importances_mean,index=X.columns).nlargest(5)
record('RandomForest',rf,note='OOB measured on ETA train portion')
# Early stopping is only on the fixed ETA validation split, never in cross-validation.
feature_fit=make_pipeline(XGBRegressor(n_estimators=500,max_depth=4,learning_rate=.05,subsample=.9,colsample_bytree=.9,random_state=SEED,n_jobs=2,tree_method='hist'),freq)
trans=feature_fit.named_steps['features'];pre=feature_fit.named_steps['preprocess']
trans.fit(xa);xat=pre.fit_transform(trans.transform(xa));xvt=pre.transform(trans.transform(xv))
xgb_early=XGBRegressor(n_estimators=500,max_depth=4,learning_rate=.05,subsample=.9,colsample_bytree=.9,random_state=SEED,n_jobs=2,tree_method='hist',early_stopping_rounds=20,eval_metric='rmse')
xgb_early.fit(xat,ya,eval_set=[(xvt,yv)],verbose=False)
best_iteration=int(xgb_early.best_iteration)
# Exhaustive grid search on training folds.
grid_base=make_pipeline(Ridge(),freq,linear=True)
grid=GridSearchCV(grid_base,{'model__alpha':np.logspace(-3,3,8)},cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
grid.fit(X,y)
record('RidgeGrid',grid.best_estimator_,grid.best_params_)
# At least 20 sampled configurations, all evaluated with the same training-only folds.
rand_base=make_pipeline(XGBRegressor(random_state=SEED,n_jobs=2,tree_method='hist'),freq)
space={'model__n_estimators':[80,120,160,220,300], 'model__max_depth':[2,3,4,5],
       'model__learning_rate':[.03,.05,.08,.12], 'model__min_child_weight':[1,3,5],
       'model__subsample':[.8,1.]}
search=RandomizedSearchCV(rand_base,space,n_iter=20,cv=cv,scoring='neg_root_mean_squared_error',random_state=SEED,n_jobs=1)
search.fit(X,y)
for i,params in enumerate(search.cv_results_['params']):
    candidate=clone(rand_base).set_params(**params)
    scores=-np.array([search.cv_results_[f'split{fold}_test_score'][i] for fold in range(5)])
    record('XGBRandom',candidate,params,scores)
# Select solely by validation RMSE; test touched once for the chosen final model.
winning=min(rows,key=lambda row:row['val_rmse'])
if winning['model']=='LinearRegression':final=linear
elif winning['model']=='KNN':final=make_pipeline(KNeighborsRegressor(**json.loads(winning['params_json'])),freq)
elif winning['model'] in ('Ridge','Lasso','ElasticNet'):
    cls={'Ridge':Ridge,'Lasso':Lasso,'ElasticNet':ElasticNet}[winning['model']]
    final=make_pipeline(cls(**json.loads(winning['params_json'])),freq,linear=True)
elif winning['model']=='RandomForest':final=rf
elif winning['model']=='RidgeGrid':final=clone(grid.best_estimator_)
else:final=clone(rand_base).set_params(**json.loads(winning['params_json']))
final.fit(X,y)
pred=final.predict(Xt)
base=rmse(yt,np.full(len(yt),y.mean()))
final_rmse=rmse(yt,pred);mae=mean_absolute_error(yt,pred);r2=r2_score(yt,pred)
rows.append({'run_id':'FINAL','model':winning['model'],'data_version':version,
             'params_json':winning['params_json'],'cv_rmse_mean':winning['cv_rmse_mean'],
             'cv_rmse_std':winning['cv_rmse_std'],'val_rmse':winning['val_rmse'],
             'test_rmse':final_rmse,'test_mae':mae,'test_r2':r2,'notes':'Only test evaluation used for model selection protocol'})
os.makedirs('experiments',exist_ok=True);os.makedirs('models',exist_ok=True);os.makedirs('reports',exist_ok=True)
pd.DataFrame(rows).to_csv('experiments/experiment_log.csv',index=False)
joblib.dump(final,'models/eta_pipeline.joblib',compress=3)
size=os.path.getsize('models/eta_pipeline.joblib');assert size<25*1024*1024
sha=hashlib.sha256(open('models/eta_pipeline.joblib','rb').read()).hexdigest()
reloaded=joblib.load('models/eta_pipeline.joblib');assert np.allclose(reloaded.predict(Xt.head(5)),pred[:5])
res=yt.to_numpy()-pred
segments=[]
for city in sorted(test.city.unique()):
    mask=test.city.eq(city).to_numpy();segments.append((city,int(mask.sum()),rmse(yt[mask],pred[mask])))
distance=test.distance_km
for label,mask in [('short (<=3km)',distance.le(3)),('medium (3-7km)',distance.gt(3)&distance.le(7)),('long (>7km)',distance.gt(7)),('distance missing',distance.isna())]:
    m=mask.to_numpy();segments.append((label,int(m.sum()),rmse(yt[m],pred[m])))
report=['# Part B Stage 1: ETA regression','',f'Target: delivery_time_min. Regression success metric: RMSE in minutes. Baseline predicts the training mean. Baseline test RMSE: **{base:.4f}**. Target: at least 30% reduction.','',f'Final selected model: **{winning["model"]}** based on fixed training validation split, not test. Final test RMSE **{final_rmse:.4f}**, MAE **{mae:.4f}**, R² **{r2:.4f}**; improvement **{100*(1-final_rmse/base):.2f}%**; target {"met" if final_rmse<=.7*base else "not met"}.','', '## Leakage register','', '| Excluded column | Reason |','|---|---|']
report += [f'| {name} | {reason} |' for name,reason in [('order_id','identifier'),('customer_id','identifier, not behavioural predictor'),('restaurant_id','replaced by training frequency and restaurant attributes'),('order_ts','replaced by derived hour features'),('delivery_time_min','target'),('cancelled','other target, unavailable at ETA time'),('refund_issued','post-outcome leakage'),('is_value_outlier','audit-only flag, not an operational input')]]
report += ['', 'prep_time_min and rider_load are retained under the assumption that the kitchen estimate and dispatch load are available when the ETA is shown. If unavailable in deployment, retraining without them is mandatory.','',f'Linear preprocessing matrix: **{matrix.shape[1]}** columns; with intercept, rank **{rank}** of **{matrix.shape[1]+1}**. One-hot uses drop=first; dummy coefficients are relative to their omitted baseline category.','', '## KNN cross-validation','',pd.DataFrame(kt,columns=['k','mean_cv_rmse']).to_markdown(index=False,floatfmt='.4f'),'','## Regularisation cross-validation','',reg_df.to_markdown(index=False,floatfmt='.4f'),'',f'Lasso zero coefficients ({len(zero_features)}): {list(zero_features)}. L1 penalty can make exact zeros; Ridge L2 shrinks without ordinarily setting coefficients to zero.','', '## Linear top coefficients','',coef.to_frame('coefficient_minutes_per_scaled_unit').to_markdown(floatfmt='.4f'),'','Numeric coefficients are minutes per one standard deviation because inputs were scaled. Categorical dummy coefficients represent differences from the omitted category.','', '## Tree ensembles','',f'Random forest OOB R²: {rf_oob:.4f}; fixed validation R²: {rf_val:.4f}. XGBoost early-stopping best iteration: {best_iteration}.','', 'Random forest impurity importance:','',impurity.to_frame('importance').to_markdown(floatfmt='.4f'),'','Permutation importance on original columns (RMSE change):','',perm_top.to_frame('importance').to_markdown(floatfmt='.4f'),'','Impurity importance is biased toward high-cardinality or flexible splits; permutation importance measures predictive degradation and can distribute importance across correlated inputs.','', '## Validation and experiments','',f'80/20 ETA validation split of training only, seed 42; 5-fold shuffled CV seed 42. Exhaustive Ridge grid (8 strengths), XGBoost random search (20 configurations). Test metrics appear only in FINAL experiment row. Train SHA-256: `{version}`.','', '## Residual analysis','',f'Residual mean: {res.mean():.4f} minutes; standard deviation: {res.std(ddof=1):.4f} minutes. Typical absolute error: {mae:.4f} minutes.','',pd.DataFrame(segments,columns=['segment','orders','RMSE']).to_markdown(index=False,floatfmt='.4f'),'',f'Distance-missing residual SD: {res[distance.isna().to_numpy()].std(ddof=1):.4f} minutes. Compare short/medium/long RMSE to determine whether uncertainty widens with distance.','', 'Limitations: Synthetic order patterns may not generalise to real delivery conditions. The least reliable segment in the table should receive wider ETA ranges and monitoring.','', '## Saved artefact','',f'`models/eta_pipeline.joblib`: {size} bytes, SHA-256 `{sha}`. Never load joblib/pickle artefacts from untrusted sources.']
open('reports/partB_eta_model.md','w').write('\n'.join(report)+'\n')
print('ETA baseline RMSE:',round(base,4),'final:',round(final_rmse,4),'model:',winning['model'])
print('Linear rank:',rank,'/',matrix.shape[1]+1,'XGB best iteration:',best_iteration)
print('ETA artefact bytes:',size,'SHA256:',sha)
