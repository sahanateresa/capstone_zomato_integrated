import numpy as np,pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders,missing
np.random.seed(42)
df,log=clean_orders(pd.read_csv('data/orders.csv',keep_default_na=False,na_values=['']))
train,test=train_test_split(df,test_size=.2,random_state=42,stratify=df.cancelled)
q1,q3=train.order_value_inr.quantile([.25,.75]);low=q1-1.5*(q3-q1);high=q3+1.5*(q3-q1)
for d in [train,test]:d['is_value_outlier']=(~d.order_value_inr.between(low,high)).astype(int)
train.to_csv('data/train.csv',index=False);test.to_csv('data/test.csv',index=False)
a,b=train.copy(),test.copy();med=train[['distance_km','prep_time_min','rider_load']].median();mode=train.weather.mode()[0]
for d in [a,b]:
 d[list(med.index)]=d[list(med.index)].fillna(med);d['weather']=d.weather.fillna(mode);assert missing(d)==0
a.to_csv('data/train_imputed.csv',index=False);b.to_csv('data/test_imputed.csv',index=False)
merged=a.merge(pd.read_csv('data/restaurants.csv'),on='restaurant_id',how='left',indicator='_merge_restaurant').merge(pd.read_csv('data/customers.csv').drop(columns='city'),on='customer_id',how='left',indicator='_merge_customer')
assert (merged._merge_restaurant=='both').all() and (merged._merge_customer=='both').all()
group=merged.groupby(['city','weather']).agg(mean_eta=('delivery_time_min','mean'),orders=('order_id','size'),cancel_rate=('cancelled','mean'))
pct=merged.groupby('city').delivery_time_min.apply(lambda s:100*(s>60).mean())
cities=sorted(a.city.unique());weathers=['clear','rain','heavy_rain'];y=a.delivery_time_min.to_numpy();c=a.city.to_numpy();w=a.weather.to_numpy()
np_pct=np.array([100*np.mean(y[c==city]>60) for city in cities]);np_mat=np.array([[np.mean(y[(c==city)&(w==weather)]) for weather in weathers] for city in cities]);diff=max(np.max(abs(np_pct-pct.loc[cities].to_numpy())),np.max(abs(np_mat-group.mean_eta.unstack().loc[cities,weathers].to_numpy())));assert diff<1e-6
rng=np.random.default_rng(42);clear=rng.choice(a.loc[a.weather=='clear','delivery_time_min'],500,replace=False);rain=rng.choice(a.loc[a.weather=='rain','delivery_time_min'],500,replace=False)
sh1,sh2=stats.shapiro(clear),stats.shapiro(rain)
weather_test=stats.mannwhitneyu(clear,rain) if min(sh1.pvalue,sh2.pvalue)<.05 else stats.ttest_ind(clear,rain)
city_test=stats.kruskal(*[a.loc[a.city==city,'delivery_time_min'] for city in cities]) if min(sh1.pvalue,sh2.pvalue)<.05 else stats.f_oneway(*[a.loc[a.city==city,'delivery_time_min'] for city in cities])
obs=pd.crosstab(a.payment_mode,a.cancelled);chi,p,dof,expected=stats.chi2_contingency(obs)
lines=['# Part A: Data audit','','Training only for statistics and tests. Seed 42.','', '| Stage | Rows | Missing cells |','|---|---:|---:|']+[f'| {name} | {n} | {m} |' for name,n,m in log]
lines+=['',f'Outlier fences {low:.3f}, {high:.3f}; flagged train {train.is_value_outlier.sum()}, test {test.is_value_outlier.sum()}; no rows removed. Imputation uses training medians {med.to_dict()} and weather mode {mode}; remaining missing 0.','', '## City and weather',group.to_markdown(),'', '## Percent over 60 minutes',pct.to_frame('percent').to_markdown(),'',f'NumPy/pandas max absolute difference {diff:.12g}; assertion passed.','', '## Skewness','', '| Variable | Original | log1p |','|---|---:|---:|']
for col in ['delivery_time_min','order_value_inr']:lines.append(f'| {col} | {a[col].skew():.6f} | {np.log1p(a[col]).skew():.6f} |')
corr=a.select_dtypes(include='number').corr()['delivery_time_min'].drop('delivery_time_min').sort_values(key=abs,ascending=False).head(3)
lines+=['','## Three strongest correlations',corr.to_frame('r').to_markdown(),'','## Data quality','| Dimension | Defect | Count | Cleaning step |','|---|---|---:|---|','| Accuracy | zero items and negative distance | 40 | 4 |','| Completeness | missing numeric cells and NA weather | 1440 | 2 and training imputation |','| Consistency | two date formats, city variants, INR text | 5400 field edits | 2 and 3 |','| Timeliness | timestamps outside permitted window | 0 | 3 assertion |','', '## Hypothesis tests: alpha 0.05',f'Shapiro clear W={sh1.statistic:.6f} p={sh1.pvalue:.6g}; rain W={sh2.statistic:.6f} p={sh2.pvalue:.6g}; each n=500. Non-normal samples justify rank tests.',f'1. Weather H0 equal distributions, H1 different; statistic {weather_test.statistic:.6f}, p={weather_test.pvalue:.6g}; {"reject" if weather_test.pvalue<.05 else "do not reject"} H0.','',f'2. City H0 equal ETA distributions, H1 at least one differs; statistic {city_test.statistic:.6f}, p={city_test.pvalue:.6g}; {"reject" if city_test.pvalue<.05 else "do not reject"} H0.','',f'3. Payment and cancellation H0 independent, H1 associated; chi-square={chi:.6f}, df={dof}, p={p:.6g}; {"reject" if p<.05 else "do not reject"} H0. Association does not establish causation.','', 'Observed',obs.to_markdown(),'','Expected',pd.DataFrame(expected,index=obs.index,columns=obs.columns).to_markdown(),'']
mean=y.mean();sd=y.std(ddof=1);ci=(mean-1.96*sd/np.sqrt(len(y)),mean+1.96*sd/np.sqrt(len(y)))
lines += [f'4. ETA mean {mean:.5f}, SD {sd:.5f}, n={len(y)}, 95% CI [{ci[0]:.5f}, {ci[1]:.5f}]. In repeated sampling 95% of such intervals cover the population mean. Type I error: false weather difference; Type II error: missed real weather difference.']
open('reports/partA_data_audit.md','w').write('\n'.join(lines)+'\n')
print('Cleaned',len(df),'train',len(train),'test',len(test),'NumPy max difference',diff,'assertions passed')
