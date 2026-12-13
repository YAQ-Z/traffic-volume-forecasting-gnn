"""Summarize direction ablations with paired week contrasts and matched-node sensitivity."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from s04_signed_corridors import OUT,BASE

metrics=pd.read_csv(OUT/'metrics.csv'); weeks=pd.read_csv(OUT/'weeks.csv')
assert len(metrics)==36 and not metrics.duplicated(['model','graph','seed','task']).any()
e=pd.read_csv(OUT/'directed_edges.csv')
t=np.load(OUT/'evaluation_samples.npz')
m=pd.read_csv(BASE/'stations.csv').query('core').set_index('ID')
assert set(t['station']).issubset(set(m.index))
assert set(np.load(OUT/'train_samples.npz')['station'])==set(m.index)
a=m.loc[e.source].reset_index();b=m.loc[e.target].reset_index()
extract=lambda s:s.str.extract(r'^([A-Za-z]*)([0-9.]+)([A-Za-z]*)$')
p,q=extract(a.State_PM),extract(b.State_PM);delta=pd.to_numeric(q[1])-pd.to_numeric(p[1])
comparable=(a.County==b.County)&(p[0]==q[0])&(p[2]==q[2])&delta.notna()&delta.ne(0)
assert ((np.sign(delta)==np.sign(b.Abs_PM-a.Abs_PM))|~comparable).all()
print('Independent field ordering check',int(comparable.sum()))
both=np.isin(t['station'],list(set(e.source)&set(e.target)))
rows=[]
for r in metrics.query("task=='corridor'").itertuples():
    prob=np.load(OUT/f'{r.model}_{r.graph}_{r.seed}.npy')
    idx=t['corridor']&both
    rows.append(dict(model=r.model,graph=r.graph,seed=r.seed,task='both_sides_corridor',n=int(idx.sum()),
                     ap=average_precision_score(t['onset'][idx],prob[idx])))
summary=pd.concat([metrics,pd.DataFrame(rows)]).pivot_table(index=['model','graph'],columns='task',values='ap').reset_index()
summary.to_csv(OUT/'summary.csv',index=False)
diff=[]
for (model,task),g in weeks.groupby(['model','task']):
    pivot=g.pivot_table(index='week',columns='graph',values='ap')
    for strategy,ref in [('forward','symmetric'),('reverse','symmetric'),('forward','reverse'),
                         ('two_way','symmetric'),('two_way','random_two_way')]:
        d=(pivot[strategy]-pivot[ref]).to_numpy()
        rng=np.random.default_rng(2023)
        samples=rng.choice(d,(5000,len(d))).mean(1)
        diff.append(dict(model=model,task=task,graph=strategy,ref=ref,weeks=len(d),week_mean=d.mean(),
                         lo=np.quantile(samples,.025),hi=np.quantile(samples,.975)))
diff=pd.DataFrame(diff);diff.to_csv(OUT/'paired_weeks.csv',index=False)
print(summary.round(4).to_string(index=False))
print(diff.query("task=='corridor'").round(4).to_string(index=False))
labels = {g: g.replace('_', ' ') for g in ('local', 'symmetric', 'forward', 'reverse', 'two_way', 'random_two_way')}
table = ['| Neighbors | Tree onset AP | Tree corridor AP | GNN onset AP | GNN corridor AP |', '|---|---:|---:|---:|---:|']
for kind,name in labels.items():
    sel=summary[summary.graph==kind].set_index('model')
    table.append(f"| {name} | {sel.loc['boost','onset']:.4f} | {sel.loc['boost','corridor']:.4f} | {sel.loc['graphnet','onset']:.4f} | {sel.loc['graphnet','corridor']:.4f} |")
note = "# Directional neighbors in District 4\n\n" + "\n".join(table)
(OUT / "direction_results.md").write_text(note + "\n")
