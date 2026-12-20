"""Shared train/serve feature engineering. Read data from repository root."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

NUMERIC = ['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used',
           'rating','avg_prep_min','price_tier','hour','peak_hour','hour_sin','hour_cos',
           'restaurant_frequency','distance_rain','distance_band']
CATEGORICAL = ['city','weather','payment_mode','cuisine']
EXCLUDED = ['order_id','customer_id','restaurant_id','order_ts','delivery_time_min','cancelled',
            'refund_issued','is_value_outlier']

def build_features(df, freq_counts):
    """Called as the first step of each persisted model pipeline."""
    x = df.copy()
    restaurants = pd.read_csv('data/restaurants.csv')
    # Discard any previously joined attributes to avoid duplicate-column suffixes.
    x = x.drop(columns=['cuisine','rating','avg_prep_min','price_tier'],errors='ignore')
    x = x.merge(restaurants,on='restaurant_id',how='left',validate='many_to_one',sort=False)
    ts = pd.to_datetime(x['order_ts'],format='%Y-%m-%d %H:%M:%S',errors='raise')
    x['hour'] = ts.dt.hour
    x['peak_hour'] = x['hour'].between(19,21).astype(int)
    x['hour_sin'] = np.sin(2*np.pi*x['hour']/24)
    x['hour_cos'] = np.cos(2*np.pi*x['hour']/24)
    x['restaurant_frequency'] = x['restaurant_id'].map(freq_counts).fillna(0)
    x['distance_rain'] = x['distance_km']*x['weather'].isin(['rain','heavy_rain']).astype(int)
    x['distance_band'] = pd.cut(x['distance_km'],bins=[-np.inf,3,7,np.inf],labels=[0,1,2]).astype(float)
    return x[NUMERIC+CATEGORICAL]

def make_preprocessor(linear=False):
    return ColumnTransformer([
        ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                         ('onehot',OneHotEncoder(drop='first' if linear else None,handle_unknown='ignore'))]),CATEGORICAL)
    ],sparse_threshold=0)

def make_pipeline(estimator, freq_counts, linear=False):
    return Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq_counts},validate=False)),
                     ('preprocess',make_preprocessor(linear)),('model',estimator)])
