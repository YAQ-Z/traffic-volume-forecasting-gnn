"""Integrity checks for direction-aware edges and the controlled data correction."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from s04_direction_run import (METADATA, DirectionData, DirectionGraphNet, road_support,
                               masked_attention, prepare_direction)
from s04_core import ExperimentData


class DirectionIntegrity(unittest.TestCase):
    def test_same_coordinate_does_not_override_road_direction(self):
        metadata = pd.DataFrame({'Fwy':[101,101,280,101], 'Dir':['N','S','N','N']})
        d = np.zeros((4,4), dtype='float32')
        support = road_support(metadata,d)
        self.assertTrue(support[0,3])
        self.assertFalse(support[0,1])
        self.assertFalse(support[0,2])
        self.assertFalse(support.diagonal().any())

    def test_attention_does_not_invent_edges_for_sparse_or_isolated_nodes(self):
        logits = torch.randn(2,5,5,requires_grad=True)
        support = torch.zeros(5,5,dtype=torch.bool)
        support[1,2]=True; support[3,1]=True; support[3,4]=True
        a=masked_attention(logits,support)
        self.assertTrue(torch.isfinite(a).all())
        self.assertEqual(float(a.detach()[:,~support].abs().sum()),0)
        torch.testing.assert_close(a.sum(-1),torch.tensor([[0.,1.,0.,1.,0.]]).repeat(2,1))
        a.square().sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    @classmethod
    def setUpClass(cls):
        if not METADATA.exists():
            raise unittest.SkipTest('Local S04 metadata unavailable')
        cls.temp = tempfile.TemporaryDirectory()
        path,meta,cls.audit = prepare_direction(Path(cls.temp.name))
        cls.data = DirectionData(path,meta)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls,'temp'): cls.temp.cleanup()

    def test_corrected_subset_preserves_raw_values_and_temporal_labels(self):
        old=ExperimentData(ROOT/'data/processed/s04_ab/series.npz')
        positions=np.array([np.flatnonzero(old.ids==n)[0] for n in self.data.ids])
        np.testing.assert_array_equal(self.data.values,old.values[:,positions])
        np.testing.assert_array_equal(self.data.valid,old.valid[:,positions])
        self.assertTrue((self.data.metadata.anchor_km<=5).all())
        for split,idx in self.data.splits.items():
            np.testing.assert_array_equal(idx,old.splits[split])
            y,m,_=self.data.labels(idx[::100]); oy,om,_=old.labels(idx[::100])
            np.testing.assert_array_equal(y,oy[:,positions])
            np.testing.assert_array_equal(m,om[:,positions])

    def test_random_control_preserves_road_graph_degree_and_weights(self):
        a,b=self.data.graphs['road_geo'],self.data.graphs['matched_random']
        np.testing.assert_array_equal((a>0).sum(1),(b>0).sum(1))
        np.testing.assert_allclose(np.sort(a,axis=1),np.sort(b,axis=1),atol=1e-7)
        self.assertFalse(b.diagonal().any())
        self.assertFalse((self.data.graphs['road_fusion'][~self.data.road_candidates]>0).any())

    def test_dynamic_attention_varies_and_stays_on_allowed_edges(self):
        torch.manual_seed(11)
        idx=self.data.splits['validation'][[0,30,100]]
        x=torch.from_numpy(self.data.features(idx))
        model=DirectionGraphNet(x.shape[-1],self.data,'attention_road')
        with torch.no_grad(): a=model.adjacency(model.encoder(x))
        self.assertFalse((a[:,~model.support]>0).any())
        self.assertGreater(float((a[0]-a[1]).abs().sum()),0)
        static=DirectionGraphNet(x.shape[-1],self.data,'static_attention_road')
        with torch.no_grad():
            torch.testing.assert_close(static.adjacency(static.encoder(x[:1])),
                                       static.adjacency(static.encoder(x[1:])))

    def test_current_features_and_corridor_eligibility_ignore_future_changes(self):
        d=copy_data=self.data
        idx=d.splits['validation'][[90]]; t=idx[0]
        before=d.features(idx).copy()
        # Future residuals cannot change a current embedding or dynamic edge.
        old=d.residual[t+1:].copy()
        try:
            d.residual[t+1:]=987
            np.testing.assert_array_equal(before,d.features(idx))
        finally:
            d.residual[t+1:]=old
        _,mask,_=d.labels(idx)
        corridor=d.corridor_masks(idx)
        self.assertFalse((corridor & ~mask[...,1::2]).any())


if __name__=='__main__': unittest.main()
