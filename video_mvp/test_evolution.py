"""Regression tests for autonomous graph compilation, selection and recovery."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from lab.data import DETAIL
from lab.evolution import evolve, proposal, source, validate
from lab.experiment import candidate, recipe, trial
from lab.model import Stream
from lab.verify import verify
from pwsn.model import DIM, PWSN
from pwsn.train import sha


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(83)
        self.nodes = [["gate",0,2],["diff",4,1]]
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)

    def test_proposals_are_data_only(self):
        path = self.path/"proposal.json"
        for bad in ([["exec",0,2],["diff",4,1]], [["add",0,4],["diff",4,1]],
                    [["diff",True,3],["add",4,3]], [["gate",0,1]]*10):
            path.write_text(json.dumps({"round":4,"nodes":bad}))
            self.assertEqual(proposal(path,4),(None,"invalid"))
        path.write_text(json.dumps({"round":4,"nodes":self.nodes}))
        self.assertEqual(proposal(path,4),(self.nodes,"received"))
        self.assertEqual(proposal(path,5)[0],None)
        path.write_text("x"*2049)
        self.assertEqual(proposal(path,4),(None,"invalid"))

    def test_audit_cannot_affect_mutations(self):
        old = self.nodes
        for n in range(4,44):
            a = evolve(old,{"audit":{"candidate":0}},n)
            b = evolve(old,{"audit":{"candidate":1000}},n)
            self.assertEqual(validate(a),b)
            self.assertNotEqual(a,old)
            old = a

    def test_live_graph_carries_gradients_and_can_be_ablated(self):
        parent = Stream().eval()
        new = candidate(PWSN(),parent,recipe(4,0,0),False,self.nodes).eval()
        ticks = torch.randn(1,10,DIM+48*DETAIL)
        before = parent(ticks)[0]
        after = new(ticks)[0]
        torch.testing.assert_close(before,after)
        after.mean().backward()
        self.assertGreater(new.evolved.output.weight.grad.abs().sum(),0)
        with torch.no_grad():
            new.evolved.output.bias.fill_(.1)
            self.assertFalse(torch.equal(new(ticks)[0],before))
            torch.testing.assert_close(new(ticks,ablate="evolved")[0],before)
        changed = candidate(PWSN(),new,recipe(5,1,1),False,evolve(self.nodes,{},5))
        self.assertNotEqual(source(changed),source(new))

    def test_fault_triggers_retry_and_uses_new_proposal(self):
        path = self.path/"proposal.json"
        path.write_text(json.dumps({"round":4,"nodes":self.nodes}))
        val = {"incumbent":{"mse":[1.]*3},"candidate":{"mse":[.9]*3}}
        with patch("lab.experiment.fit",side_effect=[RuntimeError("nonfinite"),None]), \
                patch("lab.experiment.calibrate",return_value=[]), \
                patch("lab.experiment.measure",return_value=val):
            _,cfg,search,_ = trial(PWSN(),Stream(),[],[],"cpu",{},4,recipe(4,0,0),path)
        self.assertEqual(search["failures"][0]["nodes"],self.nodes)
        self.assertEqual(search["origin"],"automatic")
        self.assertEqual(cfg["chunk"],8)

    def test_promotion_and_rollback_rebuild_source(self):
        for accepted in (True,False):
            net = Stream(self.nodes)
            best = net if accepted else Stream()
            weight = self.path/"best.pt"
            torch.save(dict(kind="stream",nodes=best.nodes,state=best.state_dict()),weight)
            search = dict(parent=None,candidate=self.nodes,champion=best.nodes)
            for name,model in (("candidate",net),("champion",best)):
                p = self.path/(name+".py")
                p.write_text(source(model),encoding="utf8",newline="\n")
                search[name+"_sha256"] = sha(p)
                p.write_text(source(model),encoding="utf8",newline="\r\n")
            val = {"incumbent":{"mse":[1.]*3},"candidate":{"mse":[.9 if accepted else 1.1]*3}}
            info = dict(accepted=accepted,validation=val,search=search,best_sha256=sha(weight))
            (self.path/"latest.json").write_text(json.dumps(info))
            verify(self.path)
            (self.path/"candidate.py").write_text("raise SystemExit()")
            with self.assertRaises(ValueError):
                verify(self.path)
