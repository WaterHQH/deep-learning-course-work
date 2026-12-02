"""Check recorded metrics against saved predictions without retraining."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

root=Path(__file__).resolve().parent
r=root/'results'
data=np.load(r/'data_and_split.npz')
sets=[set(data[k].tolist()) for k in ['train','val','test']]
assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
assert set.union(*sets)==set(range(len(data['y'])))
pred=np.load(r/'predictions.npz')
rows=list(csv.DictReader((r/'metrics.csv').open(encoding='utf-8')))
assert len(rows)==80
for row in rows:
    key=f"{row['model']}_{row['seed']}_{row['sigma']}"
    y=data['y'][data['test']]
    assert len(pred[key])==len(y)
    assert abs(float(row['accuracy'])-accuracy_score(y,pred[key]))<1e-12
    assert abs(float(row['macro_f1'])-f1_score(y,pred[key],average='macro'))<1e-12
meta=json.loads((r/'environment.json').read_text())
assert hashlib.sha256(data['X'].tobytes()+data['y'].tobytes()).hexdigest()==meta['dataset_sha256']
assert hashlib.sha256((root/'experiment.py').read_bytes()).hexdigest()==meta['script_sha256']
print('PASS: disjoint split, 80 metric records, prediction-based accuracy/F1, dataset and script hashes')
