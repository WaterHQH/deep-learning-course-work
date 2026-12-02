"""Real, reproducible digits classification experiment. Run from this directory."""
import copy
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
SEEDS = [11, 22, 33, 44, 55]
SIGMAS = [0, .1, .2, .3, .4]
data = load_digits()
X = (data.data / 16).astype('float32')
y = data.target.astype('int64')
train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=2026)
train, val = train_test_split(train, test_size=.25, stratify=y[train], random_state=2026)
np.savez_compressed(OUT / 'data_and_split.npz', X=X, y=y, train=train, val=val, test=test)
# One paired corruption draw at each level, reused across all models and seeds.
noise = np.random.default_rng(2027).normal(size=X[test].shape).astype('float32')
noisy = {s: np.clip(X[test]+s*noise, 0, 1) for s in SIGMAS}

class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'MLP':
            self.layers = nn.Sequential(nn.Linear(64,64), nn.ReLU(), nn.Linear(64,32), nn.ReLU(), nn.Linear(32,10))
        else:
            self.layers = nn.Sequential(nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                nn.Linear(128,64), nn.ReLU(), nn.Linear(64,10))
    def forward(self, x):
        return self.layers(x if self.kind == 'MLP' else x.reshape(-1,1,8,8))

def train_net(kind, seed, augment):
    torch.manual_seed(seed)
    model = Net(kind)
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    tx, ty = torch.from_numpy(X[train]), torch.from_numpy(y[train])
    vx = torch.from_numpy(X[val])
    best, state, best_epoch = -1, None, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1,61):
        model.train()
        loss_sum = 0
        for idx in torch.randperm(len(train)).split(64):
            bx = tx[idx]
            if augment:
                bx = torch.clamp(bx + .2*torch.randn_like(bx),0,1)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(bx),ty[idx])
            loss.backward()
            opt.step()
            loss_sum += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            acc = accuracy_score(y[val],model(vx).argmax(1).numpy())
        history.append([epoch,loss_sum/len(train),acc])
        if acc > best:
            best, state, best_epoch = acc, copy.deepcopy(model.state_dict()), epoch
    elapsed = time.perf_counter()-start
    model.load_state_dict(state)
    model.eval()
    torch.save(state, OUT / f'{kind}_{augment}_{seed}.pt')
    return model, elapsed, best, best_epoch, history

rows, predictions, histories = [], {}, {}
start = time.perf_counter()
svms = []
for c in [1,10]:
    m = SVC(C=c, gamma='scale').fit(X[train],y[train])
    svms.append((accuracy_score(y[val],m.predict(X[val])),c,m))
best_val,c,svm = max(svms,key=lambda v:v[0])
svm_time = time.perf_counter()-start
for name in ['SVM','MLP','CNN','CNN+noise']:
    for seed in ([0] if name=='SVM' else SEEDS):
        if name=='SVM':
            model,elapsed,vacc,epoch,hist = svm,svm_time,best_val,0,[]
            params = int(svm.support_vectors_.size)
        else:
            model,elapsed,vacc,epoch,hist = train_net('MLP' if name=='MLP' else 'CNN',seed,name=='CNN+noise')
            params = sum(p.numel() for p in model.parameters())
        histories[f'{name}_{seed}'] = hist
        for sigma in SIGMAS:
            t0 = time.perf_counter()
            if name=='SVM':
                pred = model.predict(noisy[sigma])
            else:
                with torch.no_grad():
                    pred = model(torch.from_numpy(noisy[sigma])).argmax(1).numpy()
            infer_ms = (time.perf_counter()-t0)*1000
            predictions[f'{name}_{seed}_{sigma}'] = pred
            rows.append(dict(model=name,seed=seed,sigma=sigma,accuracy=accuracy_score(y[test],pred),
                macro_f1=f1_score(y[test],pred,average='macro'),train_seconds=elapsed,
                inference_ms=infer_ms,val_accuracy=vacc,best_epoch=epoch,parameters=params))
        print(name,seed,'done',round(elapsed,2),'sec',flush=True)

with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
np.savez_compressed(OUT/'predictions.npz',**predictions)
(OUT/'histories.json').write_text(json.dumps(histories),encoding='utf-8')
meta = dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,
    numpy=np.__version__,platform=platform.platform(),device='CPU',threads=4,
    n_train=len(train),n_val=len(val),n_test=len(test),seeds=SEEDS,svm_C=c,
    dataset_sha256=hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest(),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT/'environment.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
summary={}
for name in ['SVM','MLP','CNN','CNN+noise']:
    summary[name]={}
    for s in SIGMAS:
        r=[r for r in rows if r['model']==name and r['sigma']==s]
        summary[name][str(s)]={k:dict(mean=float(np.mean([v[k] for v in r])),
            std=float(np.std([v[k] for v in r],ddof=1)) if len(r)>1 else 0) for k in ['accuracy','macro_f1','train_seconds','best_epoch']}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.5,3.2))
for name in summary:
    ax.errorbar(SIGMAS,[summary[name][str(s)]['accuracy']['mean']*100 for s in SIGMAS],
        yerr=[summary[name][str(s)]['accuracy']['std']*100 for s in SIGMAS],marker='o',capsize=3,label=name)
ax.set(xlabel='Gaussian noise standard deviation',ylabel='Test accuracy (%)',ylim=(35,102))
ax.legend(ncol=2); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/'robustness.png',dpi=220); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.5,3.1))
for name,ax in zip(['SVM','CNN'],axs):
    pred=predictions[f'{name}_{0 if name=="SVM" else 11}_0']
    cm=confusion_matrix(y[test],pred)
    ax.imshow(cm,cmap='Blues'); ax.set(title=name,xlabel='Predicted digit',ylabel='True digit',xticks=range(10),yticks=range(10))
    for i in range(10):
        for j in range(10):
            if cm[i,j]: ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>20 else 'black')
fig.tight_layout(); fig.savefig(OUT/'confusion.png',dpi=220); plt.close(fig)
pred=predictions['CNN_11_0']
wrong=np.where(pred!=y[test])[0]
fig,axs=plt.subplots(1,6,figsize=(7.5,1.8))
for ax,j in zip(axs,wrong[:6]):
    ax.imshow(X[test[j]].reshape(8,8),cmap='gray_r',vmin=0,vmax=1); ax.set_title(f'True {y[test[j]]} / Pred {pred[j]}',fontsize=9); ax.axis('off')
for ax in axs[len(wrong[:6]):]: ax.axis('off')
fig.tight_layout(); fig.savefig(OUT/'errors.png',dpi=220); plt.close(fig)
print(json.dumps(summary,indent=2))
