import torch, torch.nn as nn, torch.nn.functional as F
class TemperatureScaler(nn.Module):
    def __init__(self,num_classes,mode='scalar'):
        super().__init__(); self.log_temperature=nn.Parameter(torch.zeros(1 if mode=='scalar' else num_classes))
    @property
    def temperature(self): return torch.exp(self.log_temperature).clamp(min=1e-3,max=100.0)
    def forward(self,logits): return logits/self.temperature
    def fit(self,logits,labels,lr=0.01,max_iter=1000,device=None):
        device=device or ('cuda' if torch.cuda.is_available() else 'cpu'); self.to(device); logits=torch.as_tensor(logits,dtype=torch.float32,device=device); labels=torch.as_tensor(labels,dtype=torch.float32,device=device)
        opt=torch.optim.LBFGS([self.log_temperature],lr=lr,max_iter=max_iter)
        def closure(): opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(self(logits),labels); loss.backward(); return loss
        opt.step(closure); return self
