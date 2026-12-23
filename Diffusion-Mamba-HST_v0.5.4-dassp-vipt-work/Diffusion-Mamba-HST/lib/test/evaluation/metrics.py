import numpy as np
def overlap_xywh(pred,gt):
    pred=np.asarray(pred,float); gt=np.asarray(gt,float)
    lo=np.maximum(pred[:,:2],gt[:,:2]); hi=np.minimum(pred[:,:2]+pred[:,2:],gt[:,:2]+gt[:,2:])
    inter=np.maximum(hi-lo,0).prod(1)
    union=np.maximum(pred[:,2:],0).prod(1)+np.maximum(gt[:,2:],0).prod(1)-inter
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def scores(pred,gt,valid=None):
    p=np.asarray(pred,float); g=np.asarray(gt,float)
    if p.shape!=g.shape or p.ndim!=2 or p.shape[1]!=4: raise ValueError("xywh shape mismatch")
    if not np.isfinite(p).all(): raise ValueError("non-finite prediction")
    if valid is not None: p,g=p[np.asarray(valid,bool)],g[np.asarray(valid,bool)]
    if not len(p): raise ValueError("no evaluated frames")
    iou=overlap_xywh(p,g); e=np.linalg.norm(p[:,:2]+p[:,2:]/2-g[:,:2]-g[:,2:]/2,axis=1)
    thresholds=np.linspace(0,1,21); dist=np.arange(51)
    success=(iou[:,None]>thresholds).mean(0)
    precision=(e[:,None]<=dist).mean(0)
    return {"AUC":float(success.mean()),"DP20":float(precision[20]),"mean_iou":float(iou.mean()),"frames":len(p),"success_thresholds":thresholds.tolist(),"success_curve":success.tolist(),"precision_thresholds":dist.tolist(),"precision_curve":precision.tolist()}

def ostrack_hot_scores(pred,gt):
    """Match the local OSTrack/SST HOT2023 extract_results default OPE rules.

    Includes the GT-initialized first frame and divides success/precision by
    the entire sequence length, including invalid GT frames.
    """
    p=np.asarray(pred,float).copy();g=np.asarray(gt,float)
    if p.shape!=g.shape or p.ndim!=2 or p.shape[1]!=4 or not len(p):
        raise ValueError("xywh shape mismatch")
    if not np.isfinite(p).all() or (p[:,2:]<0).any():
        raise ValueError("invalid prediction")
    for i in range(1,len(p)):
        if (p[i,2:]==0).any():p[i]=p[i-1]
    p[0]=g[0]
    valid=(g[:,2:]>0).all(1)
    lo=np.maximum(p[:,:2],g[:,:2])
    hi=np.minimum(p[:,:2]+p[:,2:]-1,g[:,:2]+g[:,2:]-1)
    inter=np.maximum(hi-lo+1,0).prod(1)
    union=p[:,2:].prod(1)+g[:,2:].prod(1)-inter
    iou=np.divide(inter,union,out=np.zeros(len(p)),where=union!=0)
    center=p[:,:2]+0.5*(p[:,2:]-1)
    gt_center=g[:,:2]+0.5*(g[:,2:]-1)
    error=np.linalg.norm(center-gt_center,axis=1)
    iou[~valid]=-1;error[~valid]=np.inf
    thresholds=np.linspace(0,1,21);dist=np.arange(51)
    success=(iou[:,None]>thresholds).mean(0)
    precision=(error[:,None]<=dist).mean(0)
    return {"AUC":float(success.mean()),"DP20":float(precision[20]),
            "mean_iou":float(iou[valid].mean()) if valid.any() else 0.0,"frames":len(p),
            "success_thresholds":thresholds.tolist(),"success_curve":success.tolist(),
            "precision_thresholds":dist.tolist(),"precision_curve":precision.tolist()}
def aggregate(seq):
    # Sequence-weighted as primary; frame-weighted secondary. Both explicitly reported.
    if not seq: raise ValueError("no scored sequences")
    weights=np.asarray([s["frames"] for s in seq],float)
    out={}
    for k in ("AUC","DP20","mean_iou"):
        values=[s[k] for s in seq]; out[k]=float(np.mean(values)); out[k+"_frame_weighted"]=float(np.average(values,weights=weights))
    for k in ("success_curve","precision_curve"):
        out[k]=np.mean([s[k] for s in seq],axis=0).tolist()
    out["success_thresholds"]=seq[0]["success_thresholds"]; out["precision_thresholds"]=seq[0]["precision_thresholds"]
    out["sequences"]=len(seq);out["frames"]=int(weights.sum())
    return out
