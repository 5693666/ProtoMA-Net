"""2D binary boundary metrics at the immutable evaluation grid, unit pixel.

ASD equals the existing project's equal-direction mean. ASSD_points additionally
reports the point-pooled mean. Surface Dice counts 3x3-erosion boundary pixels
uniformly (not subpixel contour arc length and not DeepMind surfel weighting).
"""
import numpy as np
from scipy import ndimage

TOLERANCES=(1,2,3)


def boundary(mask):
    mask=np.asarray(mask,dtype=bool)
    return mask & ~ndimage.binary_erosion(mask,structure=np.ones((3,3)),border_value=0)


def distances(pred,gt):
    bp,bg=boundary(pred),boundary(gt)
    if not bp.any() and not bg.any():
        return np.array([0.],dtype=np.float32),np.array([0.],dtype=np.float32),bp,bg
    if not bp.any() or not bg.any():
        penalty=float(np.hypot(*pred.shape))
        v=np.array([penalty],dtype=np.float32)
        return v,v,bp,bg
    return (ndimage.distance_transform_edt(~bg)[bp].astype(np.float32),
            ndimage.distance_transform_edt(~bp)[bg].astype(np.float32),bp,bg)


def calculate(pred,gt):
    pred=np.asarray(pred,dtype=bool);gt=np.asarray(gt,dtype=bool)
    assert pred.ndim==2 and pred.shape==gt.shape
    tp=int((pred&gt).sum());fp=int((pred&~gt).sum());fn=int((~pred&gt).sum())
    d1,d2,bp,bg=distances(pred,gt);den=2*tp+fp+fn
    state='both_empty' if not pred.any() and not gt.any() else 'gt_empty_FP' if not gt.any() else 'pred_empty_FN' if not pred.any() else 'both_nonempty'
    result=dict(Dice=2*tp/den if den else 0.,IoU=tp/(tp+fp+fn) if tp+fp+fn else 0.,
        HD95=float(np.percentile(np.concatenate([d1,d2]),95)),
        ASD=float((d1.mean()+d2.mean())/2),
        ASSD_points=float(np.concatenate([d1,d2]).mean()),
        TP=tp,FP=fp,FN=fn,gt_pixels=int(gt.sum()),pred_pixels=int(pred.sum()),
        gt_boundary_points=int(bg.sum()),pred_boundary_points=int(bp.sum()),empty_state=state)
    for tolerance in TOLERANCES:
        result[f'SurfaceDice_{tolerance}px']=(1. if state=='both_empty' else 0. if state in ('gt_empty_FP','pred_empty_FN') else
            float(((d1<=tolerance).sum()+(d2<=tolerance).sum())/(len(d1)+len(d2))))
    return result
