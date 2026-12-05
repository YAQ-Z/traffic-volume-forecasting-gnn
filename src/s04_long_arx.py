"""Station-specific conditional ARIMA(1,1,0) with causal seasonal flow regressors."""
import numpy as np
import pandas as pd
from s04_long_models import Dataset, DEST, blocks, summarize


def regressors(f):
    last=f[:,:,95]
    columns=[np.ones_like(last),last-f[:,:,94]]
    # Recent daily level and the historic daily/weekly/monthly level and slope.
    # A complete seasonal window is required to enter its two regressors.
    for center,coverage in [(98,143),(103,144),(108,145)]:
        ok=f[:,:,coverage]==1
        columns.extend([np.where(ok,f[:,:,center]-last,0.),
                        np.where(ok,f[:,:,center]-f[:,:,center-1],0.),ok.astype('float32')])
    days=f[:,:,146]
    avg=np.divide(f[:,:,111:141].mean(-1),days,out=np.zeros_like(last),where=days>0)
    columns.extend([np.where(days>0,avg-last,0.),days])
    return np.stack(columns,axis=-1).astype('float64')


def main():
    d=Dataset()
    gram=rhs=None
    for ix in blocks(d.ix['train']):
        f=d.x[ix]
        mask=d.mask[ix]
        v=regressors(f)*mask[:,:,None]
        z=(np.nan_to_num(d.y[ix])-d.mu)/d.sd-f[:,:,95]
        if gram is None:
            gram=np.zeros((len(d.ids),v.shape[-1],v.shape[-1]))
            rhs=np.zeros((len(d.ids),v.shape[-1]))
        v=v.transpose(1,0,2)
        gram+=v.transpose(0,2,1)@v
        rhs+=(v.transpose(0,2,1)@z.T[:,:,None]).squeeze(-1)
    beta=np.linalg.solve(gram+np.eye(gram.shape[-1])*1e-4,rhs[:,:,None]).squeeze(-1)
    np.save(DEST/'ARX_coefficients.npy',beta)
    def predict(ix):
        f=d.x[ix]
        delta=np.einsum('bnd,nd->bn',regressors(f),beta)
        est=np.maximum(0,(f[:,:,95]+delta)*d.sd+d.mu).astype('float32')
        return est[d.mask[ix]],d.y[ix][d.mask[ix]]
    out=[]
    summarize(out,'Seasonal_ARX','month_and_daily_means',d,predict,('val','2024','2025'))
    pd.DataFrame(out).to_csv(DEST/'arx_scores.csv',index=False)
    print(out[-1],flush=True)


if __name__=='__main__':
    main()
