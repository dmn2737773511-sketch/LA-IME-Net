import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from .loader import ECGNPZDataset, DEFAULT_LABELS
from .metrics import predictive_entropy, topk_summary
def load_checkpoint(model,checkpoint_path,device):
    ckpt=torch.load(checkpoint_path,map_location=device); state=ckpt.get('model_state_dict',ckpt.get('state_dict',ckpt)); model.load_state_dict(state,strict=False); return model
@torch.no_grad()
def predict_npz(model,npz_path,batch_size=32,device=None,x_key='x',labels=DEFAULT_LABELS):
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu'); ds=ECGNPZDataset(npz_path,x_key=x_key,y_key=None,normalize=True); loader=DataLoader(ds,batch_size=batch_size,shuffle=False); model=model.to(device).eval(); outs=[]
    for x in loader: outs.append(model(x.to(device)).cpu())
    logits=torch.cat(outs).numpy(); probs=1/(1+np.exp(-logits)); return logits,probs,make_inference_table(probs,labels)
def make_inference_table(probs,labels=DEFAULT_LABELS,uncertainty_threshold=0.60):
    top_l,top_p=topk_summary(probs,labels,3); ent=predictive_entropy(probs); rows=[]
    for i in range(len(probs)):
        r={'case_index':i,'top1_label':top_l[i,0],'top1_probability':float(top_p[i,0]),'top2_label':top_l[i,1],'top2_probability':float(top_p[i,1]),'top3_label':top_l[i,2],'top3_probability':float(top_p[i,2]),'uncertainty_entropy':float(ent[i]),'uncertainty_percent':float(ent[i]*100),'review_flag':bool(ent[i]>=uncertainty_threshold)}
        for j,lab in enumerate(labels): r[f'prob_{lab}']=float(probs[i,j])
        rows.append(r)
    return pd.DataFrame(rows)
