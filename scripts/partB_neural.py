"""PyTorch challenger; requires torch CPU. Explicitly fails if torch is absent."""
import json,random
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score,precision_score,recall_score
try:
 import torch
 from torch import nn
 from torch.utils.data import TensorDataset,DataLoader
except ImportError as exc:
 raise SystemExit('PyTorch CPU is not installed; neural challenger NOT trained. Install torch CPU and rerun.') from exc
random.seed(42);np.random.seed(42);torch.manual_seed(42)
class CancelMLP(nn.Module):
 def __init__(self,n):
  super().__init__();self.net=nn.Sequential(nn.Linear(n,64),nn.BatchNorm1d(64),nn.ReLU(),nn.Linear(64,32),nn.BatchNorm1d(32),nn.ReLU(),nn.Linear(32,1))
  for m in self.modules():
   if isinstance(m,nn.Linear):nn.init.kaiming_normal_(m.weight,nonlinearity='relu');nn.init.zeros_(m.bias)
 def forward(self,x):return self.net(x).squeeze(-1)
train=pd.read_csv('data/train.csv');test=pd.read_csv('data/test.csv');pipeline=joblib.load('models/cancel_pipeline.joblib')
features=pipeline.named_steps['features'];pre=pipeline.named_steps['preprocess']
X=np.asarray(pre.transform(features.transform(train)),dtype='float32');Xt=np.asarray(pre.transform(features.transform(test)),dtype='float32')
y=train.cancelled.to_numpy(dtype='float32');yt=test.cancelled.to_numpy(dtype='float32')
xa,xv,ya,yv=train_test_split(np.arange(len(y)),y,test_size=.2,stratify=y,random_state=42)
model=CancelMLP(X.shape[1]);formula=(X.shape[1]+1)*64+(64+1)*32+(32+1)*1+2*64+2*32
actual=sum(p.numel() for p in model.parameters());assert formula==actual
loader=DataLoader(TensorDataset(torch.from_numpy(X[xa]),torch.from_numpy(ya)),batch_size=256,shuffle=True)
optimizer=torch.optim.Adam(model.parameters(),lr=.001)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3)
loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(ya==0).sum()/max(1,(ya==1).sum())],dtype=torch.float32))
best=-1;wait=0;history=[]
for epoch in range(1,61):
 model.train();losses=[]
 for xb,yb in loader:
  optimizer.zero_grad();out=model(xb);loss=loss_fn(out,yb);loss.backward();optimizer.step();losses.append(loss.item())
 model.eval()
 with torch.no_grad():probs=torch.sigmoid(model(torch.from_numpy(X[xv]))).numpy()
 ap=average_precision_score(yv,probs);scheduler.step(ap)
 history.append((epoch,np.mean(losses),ap,optimizer.param_groups[0]['lr']))
 if ap>best+1e-6:best=ap;wait=0;torch.save(model.state_dict(),'models/cancel_mlp.pt')
 else:wait+=1
 if wait>=8:break
reloaded=CancelMLP(X.shape[1]);reloaded.load_state_dict(torch.load('models/cancel_mlp.pt',map_location='cpu',weights_only=True));reloaded.eval()
model.load_state_dict(torch.load('models/cancel_mlp.pt',map_location='cpu',weights_only=True));model.eval()
with torch.no_grad():
 assert np.allclose(model(torch.from_numpy(X[xv])).numpy(),reloaded(torch.from_numpy(X[xv])).numpy(),atol=1e-6)
 prob=torch.sigmoid(reloaded(torch.from_numpy(Xt))).numpy()
threshold=json.load(open('models/cancel_threshold.json'))['threshold'];pred=prob>=threshold
cost=1000*(120*np.sum((yt==1)&(~pred))+15*np.sum((yt==0)&pred))/len(yt)
lines=['# Part B Stage 3: Neural challenger','',f'Parameter count formula={formula}, torch={actual}. Best validation PR-AUC {best:.5f}, early stopping at epoch {epoch}.','',pd.DataFrame(history,columns=['epoch','loss','val_PR_AUC','learning_rate']).to_markdown(index=False,floatfmt='.6f'),'','Checkpoint reload assertion passed.','',f'Test PR-AUC {average_precision_score(yt,prob):.5f}, precision {precision_score(yt,pred,zero_division=0):.5f}, recall {recall_score(yt,pred):.5f}, cost INR/1000 {cost:.2f}.','', 'Recommendation: Compare this result to the saved cancellation model on the identical test orders before replacing the interpretable baseline.']
open('reports/partB_neural_challenger.md','w').write('\n'.join(lines)+'\n')
print('Neural model parameters',actual,'test PR-AUC',round(average_precision_score(yt,prob),4))
