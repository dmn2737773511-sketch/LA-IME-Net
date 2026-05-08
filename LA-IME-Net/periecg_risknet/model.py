from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class ModelConfig:
    in_leads:int=7; num_classes:int=13; seq_len:int=1000; d_model:int=160; dropout:float=0.06; use_mamba_ssm:bool=False

class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, k, stride=1, dilation=1):
        super().__init__(); pad=(k//2)*dilation
        self.net=nn.Sequential(nn.Conv1d(cin,cout,k,stride=stride,padding=pad,dilation=dilation,bias=False),nn.BatchNorm1d(cout),nn.GELU())
    def forward(self,x): return self.net(x)

class LeadAttention(nn.Module):
    def __init__(self,in_leads,hidden=64):
        super().__init__(); self.pool=nn.AdaptiveAvgPool1d(1); self.gate=nn.Sequential(nn.Linear(in_leads,hidden),nn.GELU(),nn.Linear(hidden,in_leads))
    def forward(self,x):
        w=torch.softmax(self.gate(self.pool(x).squeeze(-1)),dim=-1)
        return x*w.unsqueeze(-1), w

class InceptionResNetExpert(nn.Module):
    def __init__(self,in_leads,d_model,dropout):
        super().__init__(); b=d_model//4
        self.b1=ConvBNAct(in_leads,b,7); self.b2=ConvBNAct(in_leads,b,15); self.b3=ConvBNAct(in_leads,b,31); self.b4=ConvBNAct(in_leads,b,63)
        self.proj=nn.Conv1d(b*4,d_model,1); self.res=nn.Conv1d(in_leads,d_model,1); self.norm=nn.BatchNorm1d(d_model); self.drop=nn.Dropout(dropout)
    def forward(self,x):
        z=torch.cat([self.b1(x),self.b2(x),self.b3(x),self.b4(x)],dim=1)
        z=self.drop(F.gelu(self.norm(self.proj(z)+self.res(x))))
        return z.mean(dim=-1)

class CNNLSTMExpert(nn.Module):
    def __init__(self,in_leads,d_model,dropout):
        super().__init__(); self.cnn=nn.Sequential(ConvBNAct(in_leads,d_model//2,11,2),ConvBNAct(d_model//2,d_model,9,2))
        self.lstm=nn.LSTM(d_model,d_model//2,batch_first=True,bidirectional=True); self.drop=nn.Dropout(dropout)
    def forward(self,x):
        z=self.cnn(x).transpose(1,2); out,_=self.lstm(z); return self.drop(out.mean(dim=1))

class CNNTransformerExpert(nn.Module):
    def __init__(self,in_leads,d_model,dropout):
        super().__init__(); self.tokenizer=nn.Sequential(ConvBNAct(in_leads,d_model,15,4),ConvBNAct(d_model,d_model,7,2))
        layer=nn.TransformerEncoderLayer(d_model=d_model,nhead=4,dim_feedforward=d_model*2,dropout=dropout,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,1); self.norm=nn.LayerNorm(d_model)
    def forward(self,x):
        z=self.tokenizer(x).transpose(1,2); return self.norm(self.encoder(z).mean(dim=1))

class FallbackStateSpaceBlock(nn.Module):
    def __init__(self,d_model,dropout):
        super().__init__(); self.dw=nn.Conv1d(d_model,d_model,9,padding=4,groups=d_model); self.pw=nn.Conv1d(d_model,d_model*2,1); self.norm=nn.BatchNorm1d(d_model); self.drop=nn.Dropout(dropout)
    def forward(self,z):
        x=z.transpose(1,2); h=self.dw(x); a,b=self.pw(h).chunk(2,dim=1); y=a*torch.sigmoid(b); return self.drop(F.gelu(self.norm(y+x))).transpose(1,2)

class MambaFallbackExpert(nn.Module):
    def __init__(self,in_leads,d_model,dropout,use_mamba_ssm=False):
        super().__init__(); self.proj=nn.Sequential(ConvBNAct(in_leads,d_model,11,4),ConvBNAct(d_model,d_model,7,2)); self.norm=nn.LayerNorm(d_model)
        if use_mamba_ssm:
            try:
                from mamba_ssm.modules.mamba_simple import Mamba
                self.block=Mamba(d_model=d_model,d_state=16,d_conv=4,expand=2)
            except Exception: self.block=FallbackStateSpaceBlock(d_model,dropout)
        else: self.block=FallbackStateSpaceBlock(d_model,dropout)
    def forward(self,x):
        z=self.proj(x).transpose(1,2); return self.norm(self.block(z)).mean(dim=1)

class ExpertGating(nn.Module):
    def __init__(self,d_model,n_experts=4,dropout=0.06):
        super().__init__(); self.gate=nn.Sequential(nn.Linear(d_model*n_experts,d_model),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,n_experts))
    def forward(self,experts):
        w=torch.softmax(self.gate(experts.flatten(1)),dim=-1); return torch.sum(experts*w.unsqueeze(-1),dim=1), w

class LAIMENet(nn.Module):
    def __init__(self,config:Optional[ModelConfig]=None):
        super().__init__(); c=config or ModelConfig(); self.config=c
        self.lead_attention=LeadAttention(c.in_leads)
        self.morphology_expert=InceptionResNetExpert(c.in_leads,c.d_model,c.dropout)
        self.temporal_expert=CNNLSTMExpert(c.in_leads,c.d_model,c.dropout)
        self.dependency_expert=CNNTransformerExpert(c.in_leads,c.d_model,c.dropout)
        self.state_space_expert=MambaFallbackExpert(c.in_leads,c.d_model,c.dropout,c.use_mamba_ssm)
        self.gating=ExpertGating(c.d_model,4,c.dropout)
        self.head=nn.Sequential(nn.LayerNorm(c.d_model),nn.Linear(c.d_model,c.d_model//2),nn.GELU(),nn.Dropout(c.dropout),nn.Linear(c.d_model//2,c.num_classes))
    def forward(self,x,return_aux=False):
        x,lead_w=self.lead_attention(x)
        experts=torch.stack([self.morphology_expert(x),self.temporal_expert(x),self.dependency_expert(x),self.state_space_expert(x)],dim=1)
        fused,expert_w=self.gating(experts); logits=self.head(fused)
        if return_aux: return logits, {'lead_weights':lead_w,'expert_weights':expert_w,'fused':fused}
        return logits

def build_model(in_leads=7,num_classes=13,seq_len=1000,d_model=160,dropout=0.06,use_mamba_ssm=False):
    return LAIMENet(ModelConfig(in_leads,num_classes,seq_len,d_model,dropout,use_mamba_ssm))
