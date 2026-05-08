import argparse, torch
from periecg_risknet.model import build_model
from periecg_risknet.inference import load_checkpoint, predict_npz
from periecg_risknet.loader import save_predictions_npz, DEFAULT_LABELS
p=argparse.ArgumentParser(); p.add_argument('--input_npz',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--out_npz',required=True); p.add_argument('--out_xlsx'); p.add_argument('--batch_size',type=int,default=32); a=p.parse_args()
device='cuda' if torch.cuda.is_available() else 'cpu'; model=load_checkpoint(build_model(),a.checkpoint,device); logits,probs,table=predict_npz(model,a.input_npz,a.batch_size,device)
save_predictions_npz(a.out_npz,probs,labels=DEFAULT_LABELS,logits=logits)
if a.out_xlsx: table.to_excel(a.out_xlsx,index=False)
print('[Saved]',a.out_npz)
