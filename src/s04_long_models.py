"""Aligned splits, validation ablations, and station-only tabular comparators."""
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib

from s04_long_panel import DEST, PANEL, YEARS, NFEATURES
from s04_flow_panel import VAL, TEST
from s04_flow_forecast import metrics

MODES=('2h','24h','day','week','month','continuous30')
GROUPS=(slice(0,88),slice(88,96),slice(96,101),slice(101,106),slice(106,111),slice(111,141))
WIDTH=NFEATURES+len(GROUPS)
SPLITS=('train','val','2024','2025')


def indices(mode):
    end={'2h':96,'24h':96,'day':101,'week':106,'month':111,'continuous30':141}[mode]
    start=88 if mode=='2h' else 0
    groups=[NFEATURES+i for i,g in enumerate(GROUPS) if g.start>=start and g.stop<=end]
    return np.r_[np.arange(start,end),groups]


class Dataset:
    def __init__(self):
        self.ids=np.load(PANEL/'station_ids.npy')
        scale=np.load(PANEL/'training_scalers.npz')
        self.mu,self.sd=scale['local_mean'],scale['local_sd']
        def combine(name):
            return np.concatenate([np.load(PANEL/str(y)/(name+'.npy')) for y in YEARS])
        self.times=combine('times')
        self.y=combine('target')
        self.mask=combine('eligible')
        self.ix={}
        manifest=json.loads((PANEL/'splits.json').read_text())
        for s,mask in [('train',self.times<VAL),('val',(self.times>=VAL)&(self.times<TEST)),
                       ('2024',(self.times>=TEST)&(self.times<np.datetime64('2025-01-01'))),
                       ('2025',self.times>=np.datetime64('2025-01-01'))]:
            self.ix[s]=np.flatnonzero(mask)
            r,n=np.nonzero(self.mask[mask])
            minutes=self.times[self.ix[s][r]].astype('datetime64[m]').astype('int32')
            assert hashlib.sha256(minutes.tobytes()+n.astype('int16').tobytes()).hexdigest()==manifest[s]['row_sha256']
        self.x=np.load(DEST/'matrix.npy',mmap_mode='c')

    def rows(self, origins):
        mask=self.mask[origins]
        _,nodes=np.nonzero(mask)
        return self.x[origins][mask],self.y[origins][mask],nodes


def pack():
    final=DEST/'matrix.npy'
    if final.exists():
        return
    raw=[np.load(DEST/f'inputs_{y}.npy',mmap_mode='r') for y in YEARS]
    tmp=DEST/'matrix_partial.npy'
    mat=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',
                                 shape=(sum(len(a) for a in raw),raw[0].shape[1],WIDTH))
    k=0
    for arr in raw:
        for lo in range(0,len(arr),16):
            a=arr[lo:lo+16].astype('float32')
            finite=np.isfinite(a)
            block=mat[k:k+len(a)]
            block[:,:,:NFEATURES]=np.nan_to_num(a)
            for i,g in enumerate(GROUPS):
                block[:,:,NFEATURES+i]=finite[:,:,g].mean(axis=-1)
            k+=len(a)
    mat.flush()
    tmp.replace(final)


def blocks(ix,size=32):
    for lo in range(0,len(ix),size):
        yield ix[lo:lo+size]


def summarize(out, model, mode, d, predict, splits, save=False):
    combined=[]
    for s in splits:
        predictions=[]
        labels=[]
        for ix in blocks(d.ix[s]):
            p,y=predict(ix)
            assert p.shape==y.shape and np.isfinite(p).all()
            predictions.append(p)
            labels.append(y)
        p,y=np.concatenate(predictions),np.concatenate(labels)
        out.append(dict(model=model,mode=mode,split=s,**metrics(y,p)))
        if save:
            np.save(DEST/f'{model}_{mode}_{s}.npy',p)
        if s in ('2024','2025'):
            combined.append((p,y))
    if len(combined)==2:
        p,y=(np.concatenate(t) for t in zip(*combined))
        out.append(dict(model=model,mode=mode,split='test',**metrics(y,p)))


def tabular():
    pack()
    d=Dataset()
    # Accumulating normal equations once lets each nested ridge fit use exactly the same rows.
    gram=np.zeros((WIDTH+1,WIDTH+1),np.float64)
    rhs=np.zeros(WIDTH+1,np.float64)
    for ix in blocks(d.ix['train']):
        x,y,node=d.rows(ix)
        v=np.ones((len(y),WIDTH+1),np.float64)
        v[:,:-1]=x
        gram+=v.T@v
        rhs+=v.T@((y-d.mu[node])/d.sd[node])
    rows=[]
    for mode in MODES:
        cols=np.r_[indices(mode),WIDTH]
        reg=np.eye(len(cols))
        reg[-1,-1]=0
        beta=np.linalg.solve(gram[np.ix_(cols,cols)]+reg,rhs[cols])
        np.save(DEST/f'Ridge_{mode}_coef.npy',beta)
        def predict(ix):
            x,y,node=d.rows(ix)
            pred=x[:,cols[:-1]]@beta[:-1]+beta[-1]
            return np.maximum(0,pred*d.sd[node]+d.mu[node]).astype('float32'),y
        summarize(rows,'Ridge',mode,d,predict,('val','2024','2025'))
        print(mode,rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(DEST/'ridge_scores.csv',index=False)
    # Evaluate a nonlinear tree with the full long history; retain the previous short fit as reference.
    train=d.ix['train']
    count=int(d.mask[train].sum())
    xtrain=np.empty((count,WIDTH),np.float32)
    ztrain=np.empty(count,np.float32)
    at=0
    for ix in blocks(train):
        x,y,node=d.rows(ix)
        xtrain[at:at+len(y)]=x
        ztrain[at:at+len(y)]=(y-d.mu[node])/d.sd[node]
        at+=len(y)
    hist=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,learning_rate=.10,
              min_samples_leaf=50,early_stopping=False,random_state=670)
    hist.fit(xtrain,ztrain)
    del xtrain,ztrain
    joblib.dump(hist,DEST/'HistGB_continuous30.joblib')
    def tree_predict(ix):
        x,y,node=d.rows(ix)
        return np.maximum(0,hist.predict(x)*d.sd[node]+d.mu[node]).astype('float32'),y
    scores=[]
    summarize(scores,'HistGB','continuous30',d,tree_predict,('val','2024','2025'),True)
    pd.DataFrame(scores).to_csv(DEST/'tree_scores.csv',index=False)


if __name__=='__main__':
    tabular()
