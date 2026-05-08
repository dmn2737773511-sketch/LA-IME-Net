import argparse,json,numpy as np
from periecg_risknet.metrics import compute_metrics
p=argparse.ArgumentParser(); p.add_argument('--pred_npz',required=True); p.add_argument('--out_json'); a=p.parse_args()
d=np.load(a.pred_npz,allow_pickle=True); y=d['y_true'] if 'y_true' in d.files else d['y']; probs=d['y_prob'] if 'y_prob' in d.files else d['probs']
m=compute_metrics(y,probs); print(json.dumps(m,indent=2))
if a.out_json: open(a.out_json,'w',encoding='utf-8').write(json.dumps(m,indent=2))
