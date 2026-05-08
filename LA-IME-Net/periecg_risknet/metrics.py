import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
def predictive_entropy(probs,eps=1e-8,normalize=True):
    p=np.clip(probs,eps,1-eps); ent=(-p*np.log(p)-(1-p)*np.log(1-p)).sum(axis=1); return ent/(probs.shape[1]*np.log(2)) if normalize else ent
def multilabel_ece(y_true,probs,n_bins=10):
    yt=y_true.reshape(-1); yp=probs.reshape(-1); bins=np.linspace(0,1,n_bins+1); e=0.0
    for i in range(n_bins):
        m=(yp>=bins[i])&(yp<=bins[i+1]) if i==n_bins-1 else (yp>=bins[i])&(yp<bins[i+1])
        if m.sum(): e+=m.sum()/len(yp)*abs(float(yp[m].mean())-float(yt[m].mean()))
    return float(e)
def compute_metrics(y_true,probs,threshold=0.5):
    pred=(probs>=threshold).astype(int)
    return {'micro_auroc':float(roc_auc_score(y_true,probs,average='micro')),'macro_auroc':float(roc_auc_score(y_true,probs,average='macro')),'micro_auprc':float(average_precision_score(y_true,probs,average='micro')),'macro_auprc':float(average_precision_score(y_true,probs,average='macro')),'ece':multilabel_ece(y_true,probs),'micro_f1':float(f1_score(y_true,pred,average='micro',zero_division=0)),'macro_f1':float(f1_score(y_true,pred,average='macro',zero_division=0)),'mean_entropy':float(predictive_entropy(probs).mean())}
def topk_summary(probs,labels,k=3):
    idx=np.argsort(-probs,axis=1)[:,:k]; labs=np.array(labels); return labs[idx],np.take_along_axis(probs,idx,axis=1)
