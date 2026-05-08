from pathlib import Path
from typing import Optional, Sequence, Tuple
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
DEFAULT_LABELS=['NORM','AFIB','AFLT','BIGU','PACE','PSVT','SARRH','SBRAD','SR','STACH','SVARR','SVTAC','TRIGU']
def zscore_per_record(x,eps=1e-6): return (x-x.mean(axis=-1,keepdims=True))/(x.std(axis=-1,keepdims=True)+eps)
class ECGNPZDataset(Dataset):
    def __init__(self,npz_path,x_key='x',y_key='y',normalize=True):
        d=np.load(npz_path,allow_pickle=True); self.x=d[x_key].astype(np.float32); self.y=d[y_key].astype(np.float32) if y_key and y_key in d.files else None
        self.labels=[str(v.decode('utf-8') if isinstance(v,bytes) else v) for v in d['labels']] if 'labels' in d.files else DEFAULT_LABELS
        if normalize: self.x=zscore_per_record(self.x)
    def __len__(self): return len(self.x)
    def __getitem__(self,i):
        x=torch.from_numpy(self.x[i]); return x if self.y is None else (x,torch.from_numpy(self.y[i]))
def save_predictions_npz(out_path,probs,labels=DEFAULT_LABELS,y_true=None,logits=None):
    out_path=Path(out_path); out_path.parent.mkdir(parents=True,exist_ok=True); payload={'y_prob':probs.astype(np.float32),'labels':np.array(labels)}
    if y_true is not None: payload['y_true']=y_true.astype(np.float32)
    if logits is not None: payload['logits']=logits.astype(np.float32)
    np.savez_compressed(out_path,**payload)
