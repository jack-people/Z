"""Tests for continuity, temporal indexing, causality and promotion policy."""
import unittest

import numpy as np
import torch
from lab.data import DETAIL, TICKS
from lab.experiment import chunks, decide, recipe, choose_blend, candidate, calibrate
from lab.model import Stream, SLOTS
from lab.predict import forecast
from lab.sources import SPLITS, HASHES
from pwsn.model import DIM, STEPS, PWSN


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        cls.model = Stream().eval()
        cls.ticks = torch.randn(2,31,DIM+48*DETAIL)*.2

    def test_sources_disjoint(self):
        names = sum([list(v) for v in SPLITS.values()],[])
        self.assertEqual(len(set(HASHES.values())),len(names))
        self.assertEqual(set(names),set(HASHES))

    def test_alignment(self):
        rows = [np.tile(np.arange(TICKS,dtype=np.float32)[:,None],(1,DIM))]
        total = 0
        for observed, targets in chunks(rows,16,"cpu"):
            self.assertEqual(observed[0,0,0],total)
            for j,h in enumerate(STEPS):
                torch.testing.assert_close(observed[:,7:]+h,targets[:,:,j])
            total += targets.size(1)
        self.assertEqual(total+7+max(STEPS),TICKS)

    @torch.no_grad()
    def test_split_equals_continuous(self):
        x = self.ticks
        y, final = self.model(x)
        first, state = self.model(x[:,:18])
        rest, state = self.model(x[:,11:],state)
        torch.testing.assert_close(y,torch.cat((first,rest),1),atol=1e-5,rtol=1e-4)
        torch.testing.assert_close(state,final,atol=1e-5,rtol=1e-4)
        self.assertEqual(state.size(3),SLOTS)
        cold, _ = self.model(x[:,11:])
        self.assertGreater(float((rest-cold).abs().max()),1e-6)

    @torch.no_grad()
    def test_future_and_other_video_isolation(self):
        x = self.ticks.clone()
        before,_ = self.model(x)
        x[0,18:] += 1
        x[1] *= -1
        after,_ = self.model(x)
        torch.testing.assert_close(before[0,:11],after[0,:11])

    def test_can_write_to_static_cell(self):
        x = torch.zeros(1,8,DIM+48*DETAIL)
        x[0,-1,10] = 1
        net = Stream().eval()
        with torch.no_grad():
            net.spatial[-1].bias[3] = 1
        pred,_ = net(x)
        self.assertTrue((pred[0,0,:,0]>0).all())
        pred[0,0,0,0].backward()
        self.assertGreater(net.direct.weight.grad.abs().sum(),0)

    def test_guardrails(self):
        def trial(vals):
            return decide(dict(candidate=dict(mse=vals),incumbent=dict(mse=[1]*3)))[0]
        self.assertFalse(trial([1,1,1]))
        self.assertFalse(trial([1.006,.90,.9]))
        self.assertTrue(trial([1,.98,.99]))
        with self.assertRaises(ValueError):
            trial([float("nan"),.9,.9])
        self.assertNotEqual(recipe(1,0,0)["chunk"],recipe(2,1,0)["chunk"])

    @torch.no_grad()
    def test_memory_ablation_does_not_carry_information(self):
        x = self.ticks
        y,_ = self.model(x,ablate="memory")
        last,_ = self.model(x[:,-8:])
        torch.testing.assert_close(y[:,-1],last[:,0],atol=1e-5,rtol=1e-4)

    @torch.no_grad()
    def test_prediction_matches_last_tick_of_whole_clip(self):
        rgb = torch.randint(256,(31,24,32,3),dtype=torch.uint8)
        pcm = torch.zeros(31,400)
        detail = self.ticks[0,:,DIM:].reshape(31,48,-1)
        predicted = forecast(self.model,rgb,pcm,detail,chunk=7)
        z = self.model.encode(rgb,pcm)
        expected,_ = self.model(torch.cat((z,detail.flatten(1)),1)[None])
        torch.testing.assert_close(predicted,expected[0,-1],atol=1e-5,rtol=1e-4)

    def test_horizon_calibration(self):
        d = torch.eye(4).repeat(3,1,1)
        for i in range(3):
            d[i,i+1,i+1] = 0
        w = choose_blend(d)
        torch.testing.assert_close(w.sum(1),torch.ones(3))
        self.assertTrue((w[:,0]>=.25).all())
        self.assertEqual(w.argmax(1).tolist(),[1,2,3])
        base = PWSN()
        net = candidate(base,base,recipe(3,2,2),False).eval()
        rows = [np.random.default_rng(0).normal(size=(TICKS,DIM+48*DETAIL)).astype("f")]
        calibrate(net,rows,"cpu")
        torch.testing.assert_close(net.blend.sum(1),torch.ones(3))
        clone = candidate(base,net,recipe(4,0,0),False)
        torch.testing.assert_close(clone.blend,net.blend)
