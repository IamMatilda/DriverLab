"""One-to-one matching of already annotated, fully observed evaluation windows."""
from statistics import median
import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(a,b):
    common=max(0,min(a[1],b[1])-max(a[0],b[0]))
    return common/(max(a[1],b[1])-min(a[0],b[0]))


def score(reference, signals, seconds, threshold=.5):
    """Single file, type and contiguous, completely labelled window, times relative to it.
    reference: [(start,end),...]; signals: [(start,end,time_of_alert),...].
    Caller must exclude unlabelled windows and resolve truncated events beforehand.
    """
    if not np.isfinite(seconds) or seconds<=0:raise ValueError('Нет времени с эталонной разметкой')
    for s,e,*rest in list(reference)+list(signals):
        if not 0<=s<e<=seconds or any(not 0<=t<=seconds for t in rest):
            raise ValueError('Событие за границей проверяемого окна')
    if not 0<threshold<=1:raise ValueError('Порог должен быть в (0,1]')
    n,m=len(reference),len(signals)
    j=np.array([[overlap(a,b) for b in signals] for a in reference]).reshape(n,m)
    weights=np.where(j>=threshold,j+min(n,m)+1,0.)
    ii,jj=linear_sum_assignment(weights,maximize=True)
    pairs=[]
    for i,k in zip(ii,jj):
        if j[i,k]<threshold:continue
        s,e=reference[i]
        a,b,t=signals[k]
        pairs.append(dict(ref=int(i),prediction=int(k),iou=float(j[i,k]),delay=t-s,
                          duration_error=abs((e-s)-(b-a))))
    tp=len(pairs)
    delays=[p['delay'] for p in pairs]
    return dict(pairs=pairs,tp=tp,fp=m-tp,fn=n-tp,recall=tp/n if n else None,
                false_per_hour=(m-tp)*3600/seconds,
                median_delay=median(delays) if pairs else None,
                p90_delay=float(np.percentile(delays,90)) if pairs else None)
