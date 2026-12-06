"""AI-generated causal integrity checks for the S04 pilot's actual failure modes."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from s04_data import quality
from s04_core import event_states, pair_correlation, topk_graph, LOOKAHEAD, ExperimentData
from s04_models import rolling_adjacency


class S04Integrity(unittest.TestCase):
    def test_confirmation_is_causal_but_onset_is_retrospective(self):
        high=np.array([0,1,1,1,1,0],bool)[:,None]
        valid=np.ones_like(high)
        state,known,onset,_=event_states(high,~high,valid)
        self.assertEqual(np.flatnonzero(onset[:,0]).tolist(),[1])
        self.assertEqual(np.flatnonzero(state[:,0]).tolist(),[3,4])
        prefix=event_states(high[:3],~high[:3],valid[:3])
        np.testing.assert_array_equal(state[:3],prefix[0])
        self.assertFalse(prefix[2].any())

    def test_missing_gap_does_not_create_an_onset(self):
        high=np.array([0,1,1,1,1,1,1,1,1,0,1,1,1],bool)[:,None]
        valid=np.ones_like(high);valid[4]=False
        state,known,onset,_=event_states(high,~high,valid)
        self.assertEqual(np.flatnonzero(onset[:,0]).tolist(),[1,10])
        self.assertFalse(known[5:9].any())
        self.assertFalse(state[5:9].any())

    def test_constant_flag_never_uses_future(self):
        x=np.r_[np.arange(4),np.repeat(9,20)].astype(float)[:,None]
        full=quality(x)[0]
        for end in [8,12,20]:
            np.testing.assert_array_equal(full[:end],quality(x[:end])[0])
        self.assertTrue(full[14,0])
        self.assertFalse(full[15,0])

    def test_directed_lag_orientation_and_missing_pairs(self):
        rng=np.random.default_rng(3)
        lead=rng.normal(size=2000)
        follow=np.r_[0,lead[:-1]]
        x=np.stack([lead,follow],1)
        m=np.ones_like(x,bool)
        c=pair_correlation(x[:-1],x[1:],m[:-1],m[1:])
        self.assertGreater(c[1,0],.99)
        self.assertLess(abs(c[0,1]),.1)
        m[:1900,0]=False
        c=pair_correlation(x[:-1],x[1:],m[:-1],m[1:],min_count=200)
        self.assertEqual(c[1,0],0)

    def test_rolling_graph_changes_with_history_and_respects_support(self):
        torch.manual_seed(3)
        x=torch.randn(2,12,48);x[...,24:]=1
        prior=torch.ones(12,12);support=~torch.eye(12,dtype=torch.bool)
        a=rolling_adjacency(x,prior,support)
        np.testing.assert_allclose(a.sum(-1).numpy(),1,atol=1e-6)
        self.assertEqual(int((a>0).sum(-1).min()),8)
        self.assertEqual(float(a.diagonal(dim1=-2,dim2=-1).sum()),0)
        self.assertGreater(float((a[0]-a[1]).abs().sum()),0)
        self.assertTrue(torch.isfinite(a).all())

    def test_local_data_split_and_future_feature_independence(self):
        path=Path(__file__).resolve().parents[1]/'data/processed/s04_ab/series.npz'
        if not path.exists(): self.skipTest('Prepared pilot not available')
        d=ExperimentData(path)
        for split,end in [('train','2023-03-01'),('validation','2023-04-01'),('development','2023-05-01')]:
            self.assertTrue((d.times[d.splits[split]+LOOKAHEAD]<end).all())
        t=d.splits['validation'][100]
        before=d.features(np.array([t]))
        d.log[t+1:]=999;d.z[t+1:]=999;d.residual[t+1:]=999
        for state in d.states: state[t+1:]=~state[t+1:]
        np.testing.assert_array_equal(before,d.features(np.array([t])))
        with self.assertRaises(ValueError): d.features(np.array([2015]))


if __name__=='__main__': unittest.main()
