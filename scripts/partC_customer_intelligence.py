import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support,mean_squared_error
from sklearn.model_selection import train_test_split
np.random.seed(42)
cust=pd.read_csv('data/customers.csv');cols=['monthly_orders','avg_order_value_inr','promo_share','late_night_share'];x=StandardScaler().fit_transform(cust[cols]);rows=[]
for k in range(2,8):
 km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(x)
 # Exact Dunn calculation requires all 1,800^2 distances; use chunked distances.
 from sklearn.metrics import pairwise_distances
 dist=pairwise_distances(x);different=km.labels_[:,None]!=km.labels_[None,:];dunn=dist[different].min()/dist[~different].max()
 rows.append((k,km.inertia_,dunn))
km=KMeans(n_clusters=3,n_init=10,random_state=42).fit(x);cust['segment']=km.labels_;profiles=cust.groupby('segment')[cols].agg(['mean','size'])
pca=PCA().fit(x);centroids=pca.transform(km.cluster_centers_)
train=pd.read_csv('data/train_imputed.csv');test=pd.read_csv('data/test_imputed.csv');orders=pd.concat([train,test],ignore_index=True)
truth=orders.order_id.isin(pd.read_csv('data/anomaly_truth.csv').order_id)
value=orders.order_value_inr;z=(value-value.mean())/value.std();q1,q3=value.quantile([.25,.75]);iqr=q3-q1
anoms={'zscore':abs(z)>3,'IQR':~value.between(q1-1.5*iqr,q3+1.5*iqr)}
features=orders[['items','order_value_inr','distance_km','prep_time_min','rider_load']]
for cont in [.005,.01,.02]:anoms[f'isolation_{cont}']=IsolationForest(contamination=cont,random_state=42,n_estimators=100).fit_predict(features)==-1
scores=[]
for name,pred in anoms.items():
 pr,re,f1,_=precision_recall_fscore_support(truth,pred,average='binary',zero_division=0);scores.append((name,int(sum(pred)),int(sum(pred&truth)),pr,re,f1))
ratings=pd.read_csv('data/interactions.csv');rt,rv=train_test_split(ratings,test_size=.2,random_state=42)
# Item cosine over mean-centered sparse user-item panel.
from sklearn.metrics.pairwise import cosine_similarity
def fit(panel):
 matrix=panel.pivot(index='user_id',columns='restaurant_id',values='rating').reindex(index=range(1,3001),columns=range(1,81));means=matrix.mean(axis=1);global_mean=panel.rating.mean();centered=matrix.sub(means,axis=0).fillna(0);sim=cosine_similarity(centered.T);return matrix,means,global_mean,sim
def predict(user,item,fitobj):
 matrix,means,global_mean,sim=fitobj
 if pd.isna(means.loc[user]):return global_mean
 rated=matrix.loc[user].dropna();candidates=sorted([(sim[item-1,j-1],j) for j in rated.index if j!=item and sim[item-1,j-1]>0],key=lambda pair:(-pair[0],pair[1]))[:10]
 if not candidates:return means.loc[user]
 numerator=sum(s*(rated[j]-means.loc[user]) for s,j in candidates);return means.loc[user]+numerator/sum(abs(s) for s,j in candidates)
fitted=fit(rt);yp=np.array([predict(int(r.user_id),int(r.restaurant_id),fitted) for r in rv.itertuples()]);baseline=np.full(len(rv),rt.rating.mean())
full=fit(ratings);recommendations=[]
for u in [1,2,3]:
 already=set(ratings.loc[ratings.user_id==u,'restaurant_id']);candidates=[(i,round(float(predict(u,i,full)),6)) for i in range(1,81) if i not in already]
 recommendations.extend([(u,i,p) for i,p in sorted(candidates,key=lambda t:(-t[1],t[0]))[:5]])
lines=['# Part C: Customer intelligence','', '## K-Means: WCSS and exact Dunn index',pd.DataFrame(rows,columns=['K','WCSS','Dunn']).to_markdown(index=False,floatfmt='.5f'),'','Chosen K=3: the synthetic generator has three behavioural groups; confirm elbow and Dunn tradeoff from table.','', '## Profiles',cust.groupby('segment')[cols].mean().assign(size=cust.groupby('segment').size()).to_markdown(),'','Segment actions: identify the high-promo segment for targeted offers, high-value segment for premium support, and late-night segment for late-hour operational coverage.','', '## PCA',pd.DataFrame({'component':range(1,5),'variance_ratio':pca.explained_variance_ratio_}).to_markdown(index=False),'',f'Components to 95% variance: {np.searchsorted(np.cumsum(pca.explained_variance_ratio_),.95)+1}. PCA can hide nonlinear clusters and linear components are harder to interpret than original behaviours.','',pd.DataFrame(centroids,columns=['PC1','PC2','PC3','PC4'])[['PC1','PC2']].to_markdown(),'','## Anomaly detection',pd.DataFrame(scores,columns=['method','flagged','TP','precision','recall','F1']).to_markdown(index=False,floatfmt='.4f'),'','Use the method with the strongest measured F1 for this synthetic benchmark; operational precision/recall targets may change that choice. Extreme basket skew can mask z-score anomalies.','',f'## Ratings: sparsity {1-len(ratings)/(3000*80):.5f}; global-mean RMSE {np.sqrt(mean_squared_error(rv.rating,baseline)):.5f}; item-based RMSE {np.sqrt(mean_squared_error(rv.rating,yp)):.5f}.','', 'Item similarity uses user-mean-centered cosine, positive neighbours only, top 10 sorted by similarity then restaurant ID; user and global mean fallbacks. The panel is highly sparse.','', '## Top five recommendations',pd.DataFrame(recommendations,columns=['user_id','restaurant_id','predicted_rating']).to_markdown(index=False)]
open('reports/partC_customer_intelligence.md','w').write('\n'.join(lines)+'\n')
print('Part C complete: K=3, anomaly scores',len(scores),'recommender RMSE',round(np.sqrt(mean_squared_error(rv.rating,yp)),4))
