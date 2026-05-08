from pathlib import Path
import torch
from periecg_risknet.model import build_model
from periecg_risknet.loader import save_predictions_npz
from periecg_risknet.inference import make_inference_table
out=Path('outputs'); out.mkdir(exist_ok=True); model=build_model().eval(); x=torch.randn(4,7,1000)
with torch.no_grad(): logits=model(x); probs=torch.sigmoid(logits).numpy()
table=make_inference_table(probs); print(table.head()); save_predictions_npz(out/'quickstart_predictions.npz',probs,logits=logits.numpy()); table.to_excel(out/'quickstart_predictions.xlsx',index=False); torch.save({'model_state_dict':model.state_dict()},out/'demo_checkpoint.pth')
