import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from core import features,calendar_groups,fit_thresholds,split_origins,metrics
from prepare import aggregate


class Integrity(unittest.TestCase):
    def test_missing_bin_not_zero_or_partial_sum(self):
        t=pd.date_range('2020-01-01',periods=36,freq='5min')
        frame=pd.DataFrame({'a':np.ones(36)},index=t).drop(t[2])
        frame.loc[t[12],'a']=0
        sums,complete,strict=aggregate(frame,'1h',12)
        self.assertTrue(np.isnan(sums.iloc[0,0]))
        self.assertFalse(complete.iloc[0,0])
        self.assertTrue(complete.iloc[1,0])
        self.assertFalse(strict.iloc[1,0])
        self.assertTrue(strict.iloc[2,0])

    def test_future_changes_do_not_change_past_features_or_fitted_graph(self):
        rng=np.random.default_rng(3)
        v=rng.uniform(10,100,(1000,4)).astype('float32')
        m=np.ones_like(v,bool);t=pd.date_range('2020-01-01',periods=1000,freq='1h').to_numpy()
        train=np.arange(500)
        x,*rest=features(v,m,t,train,False)
        changed=v.copy();changed[750:]*=100
        x2,*rest2=features(changed,m,t,train,False)
        np.testing.assert_array_equal(x[:750],x2[:750])
        np.testing.assert_array_equal(rest[2],rest2[2])
        groups=calendar_groups(t,False)
        for kind in ['absolute','relative']:
            np.testing.assert_array_equal(fit_thresholds(v,m,groups,train,kind=kind),fit_thresholds(changed,m,groups,train,kind=kind))

    def test_target_windows_do_not_cross_split_boundaries(self):
        t=pd.date_range('2020-01-01',periods=24*31,freq='1h').to_numpy(dtype='datetime64[ns]')
        tr,va,ev=split_origins(t,'2020-01-01','2020-01-10','2020-01-20','2020-02-01',6,24)
        self.assertTrue((t[tr+6]<np.datetime64('2020-01-10')).all())
        self.assertTrue((t[va]>=np.datetime64('2020-01-10')).all())
        self.assertTrue((t[va+6]<np.datetime64('2020-01-20')).all())
        self.assertTrue((t[ev]>=np.datetime64('2020-01-20')).all())

    def test_transition_evaluation_uses_only_eligible_current_states(self):
        now=np.array([[False,False,True,True]])
        y=np.array([[True,False,False,True]])
        p=np.array([[.9,.1,.1,.9]])
        r=metrics(y,p,now,np.ones_like(y),.5)
        self.assertEqual(r['emergence_n'],2)
        self.assertEqual(r['dissipation_n'],2)
        self.assertEqual(r['transition_macro_f1'],1)
        self.assertEqual(r['emergence_ap'],1)
        self.assertEqual(r['dissipation_ap'],1)

if __name__=='__main__':unittest.main()
