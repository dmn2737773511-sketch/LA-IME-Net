import argparse, torch, torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader
from periecg_risknet.model import build_model
from periecg_risknet.loader import ECGNPZDataset
from periecg_risknet.metrics import compute_metrics

def eval_model(model,loader,device):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loader:
            p=torch.sigmoid(model(x.to(device))).cpu(); ys.append(y); ps.append(p)
    return compute_metrics(torch.cat(ys).numpy(),torch.cat(ps).numpy())
p=argparse.ArgumentParser(); p.add_argument('--train_npz',required=True); p.add_argument('--val_npz',required=True); p.add_argument('--out_dir',default='outputs'); p.add_argument('--epochs',type=int,default=20); p.add_argument('--batch_size',type=int,default=16); p.add_argument('--lr',type=float,default=1e-3); a=p.parse_args()
device='cuda' if torch.cuda.is_available() else 'cpu'; out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); model=build_model().to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
tr=DataLoader(ECGNPZDataset(a.train_npz,y_key='y'),batch_size=a.batch_size,shuffle=True); va=DataLoader(ECGNPZDataset(a.val_npz,y_key='y'),batch_size=a.batch_size)
best=-1
for ep in range(1,a.epochs+1):
    model.train(); total=0; n=0
    for x,y in tr:
        x=x.to(device); y=y.to(device); opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(model(x),y); loss.backward(); opt.step(); total+=loss.item()*len(x); n+=len(x)
    m=eval_model(model,va,device); print(f'Epoch {ep} loss={total/n:.4f} val_micro_AUROC={m["micro_auroc"]:.4f}')
    ck={'model_state_dict':model.state_dict(),'epoch':ep,'metrics':m}; torch.save(ck,out/'last.pth')
    if m['micro_auroc']>best: best=m['micro_auroc']; torch.save(ck,out/'best.pth')
