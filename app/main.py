"""FastAPI demo service, synthetic data only."""
import json,time,datetime
from contextlib import asynccontextmanager
from pathlib import Path
import joblib,pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel,Field
from typing import Literal
from app.support import answer,REFUSAL
from guardrails.input_guard import check
from guardrails.output_guard import sanitize
from mlops.monitoring import record,metrics
state={}
@asynccontextmanager
async def lifespan(app):
 state['eta']=joblib.load('models/eta_pipeline.joblib');state['cancel']=joblib.load('models/cancel_pipeline.joblib');state['threshold']=json.load(open('models/cancel_threshold.json'))['threshold']
 yield
 state.clear()
app=FastAPI(title='Synthetic Order Intelligence',lifespan=lifespan)
class Order(BaseModel):
 order_id:int=100001
 customer_id:int=1
 restaurant_id:int=1
 order_ts:str='2026-03-01 19:30:00'
 city:Literal['Bengaluru','Mumbai','Delhi','Hyderabad','Pune']='Bengaluru'
 items:int=Field(ge=1)
 order_value_inr:float=Field(gt=0)
 distance_km:float=Field(ge=0)
 prep_time_min:float=Field(ge=0)
 rider_load:float=Field(ge=0)
 weather:Literal['clear','rain','heavy_rain']
 payment_mode:Literal['upi','card','cod','wallet']
 promo_used:int=Field(ge=0,le=1)
class Question(BaseModel):question:str=Field(min_length=1,max_length=2000)
def log(endpoint,pred,latency,flag=None):
 record(latency,flag)
 Path('logs').mkdir(exist_ok=True)
 with open('logs/predictions.jsonl','a') as f:f.write(json.dumps({'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model_version':'synthetic-v1','endpoint':endpoint,'prediction':pred,'confidence':None,'latency_ms':round(latency,3)})+'\n')
@app.get('/')
def root():return {'message':'Synthetic order intelligence API'}
@app.get('/health')
def health():return {'status':'ok'}
@app.get('/info')
def info():return {'eta_model':'synthetic-v1','cancel_model':'synthetic-v1','features':['items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used','city','restaurant_id','order_ts']}
@app.get('/metrics')
def get_metrics():return metrics()
@app.post('/predict/eta')
def eta(order:Order):
 start=time.perf_counter();value=float(state['eta'].predict(pd.DataFrame([order.model_dump()]))[0]);log('eta',round(value,3),(time.perf_counter()-start)*1000)
 return {'eta_minutes':value,'model_version':'synthetic-v1'}
@app.post('/predict/cancel-risk')
def cancel(order:Order):
 start=time.perf_counter();p=float(state['cancel'].predict_proba(pd.DataFrame([order.model_dump()]))[0,1]);flag=int(p>=state['threshold']);log('cancel-risk',round(p,5),(time.perf_counter()-start)*1000,flag)
 return {'cancel_probability':p,'flag':flag,'threshold':state['threshold'],'model_version':'synthetic-v1'}
@app.post('/support/ask')
def support(question:Question):
 start=time.perf_counter();decision=check(question.question)
 result={'answer':REFUSAL,'refused':True,'sources':[]} if decision['blocked'] else answer(question.question)
 result['answer']=sanitize(result['answer']);result['guardrails']=decision;log('support',int(result['refused']),(time.perf_counter()-start)*1000)
 return result
