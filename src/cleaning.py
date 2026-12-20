import numpy as np
import pandas as pd
MISSING=['distance_km','prep_time_min','rider_load','weather']
def missing(df):return int(df[MISSING].isna().sum().sum())
def clean_orders(df):
 log=[('Raw',len(df),missing(df))]
 df=df.drop_duplicates().copy();log.append(('1 duplicates',len(df),missing(df)))
 df['city']=df.city.str.strip().str.title().replace({'Bangalore':'Bengaluru'})
 df['weather']=df.weather.str.strip().replace({'NA':np.nan});log.append(('2 strings',len(df),missing(df)))
 df['order_value_inr']=pd.to_numeric(df.order_value_inr.astype(str).str.replace(r'INR\s*|,','',regex=True))
 s=df.order_ts.astype(str);mask=s.str.match(r'^\d{4}-');parsed=pd.Series(pd.NaT,index=df.index,dtype='datetime64[ns]')
 parsed.loc[mask]=pd.to_datetime(s.loc[mask],format='%Y-%m-%d %H:%M');parsed.loc[~mask]=pd.to_datetime(s.loc[~mask],format='%d/%m/%Y %H:%M');df['order_ts']=parsed
 log.append(('3 types',len(df),missing(df)))
 df=df[(df['items']>=1)&(df.distance_km.isna()|(df.distance_km>0))].copy();log.append(('4 impossible',len(df),missing(df)))
 assert len(df)==11960 and not df.duplicated().any()
 assert set(df.city)=={'Bengaluru','Mumbai','Delhi','Hyderabad','Pune'}
 assert df.order_ts.between('2026-01-01','2026-04-30 23:59').all()
 return df,log
