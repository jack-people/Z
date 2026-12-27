import unittest
import torch

from pwsn.model import PWSN, STEPS, WIDTH
from pwsn.train import windows, future_windows, WEIGHTS, V2_FILE, Anchor
from pwsn.predict import load
from pwsn.evaluate import roll
from v2.model import VideoPredictor
from v2.predict import load_model
from pwsn.control import load_local
from pwsn.data_checks import verify, DEV, TEST, FRESH, sources, INDEX


class FourUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        if V2_FILE.exists():
            cls.v2=load_model(V2_FILE)
        else:
            # Keep architecture and rollout tests meaningful in a source checkout.
            cls.v2=VideoPredictor().eval()
            torch.nn.init.normal_(cls.v2.temporal.net[-1].weight,std=.02)
        cls.x=torch.randn(6,8,512)*.03

    def test_labels_are_future_only(self):
        series=torch.arange(81).view(-1,1)
        wh=windows(series)
        self.assertEqual(len(wh),44)
        self.assertEqual(wh[0,:8,0].tolist(),list(range(8)))
        self.assertTrue(torch.equal(future_windows(wh)[:,:,-1,0],wh[:,7,:]+torch.tensor(STEPS)))
        self.assertEqual(future_windows(wh)[-1,-1,-1,0].item(),80)

    def test_batched_projections_are_independent(self):
        net=PWSN(self.v2)
        layer=net.backbone.project
        features=torch.randn(4,3,1,256)
        expected=layer(features).detach()
        with torch.no_grad():
            layer.w[1].zero_()
        edited=layer(features).detach()
        torch.testing.assert_close(expected[[0,2,3]],edited[[0,2,3]])
        self.assertGreater((expected[1]-edited[1]).abs().max(),0.)

    def test_exchange_and_full_backprop(self):
        net=PWSN(self.v2)
        pred,latent,h,w,r,links,z=net.predict_code(self.x)
        self.assertEqual(tuple(pred.shape),(6,3,512))
        self.assertEqual(tuple(h.shape),(6,4,WIDTH))
        self.assertEqual(tuple(latent.shape),(6,3,WIDTH))
        torch.testing.assert_close(r,torch.full_like(r,1/3))
        for weights in (w,r,links):
            torch.testing.assert_close(weights.sum(-1),torch.ones_like(weights.sum(-1)))
        self.assertTrue((links.diagonal(dim1=1,dim2=2)==0).all())
        pred.square().mean().backward()
        self.assertTrue((net.backbone.project.w.grad.norm(dim=(1,2))>0).all())
        self.assertTrue(all(p.grad is None for p in net.prior.parameters()))

    def test_time_and_anchor(self):
        net=PWSN(self.v2)
        base=net.predict_code(self.x)[-1]
        alt=net.predict_code(self.x,net.times.expand(len(self.x),-1)*2)[-1]
        self.assertFalse(torch.allclose(base,alt))
        anchor=Anchor(net,[self.x])
        self.assertEqual(anchor.loss().item(),0)
        with torch.no_grad():
            net.backbone.project.w.add_(.05)
        self.assertGreater(anchor.loss().item(),0)

    def test_v2_rollout(self):
        hats=roll(self.v2,self.x)
        torch.testing.assert_close(hats[:,0],self.v2.temporal(self.x))
        t=self.x.clone()
        for step in range(1,31):
            p=self.v2.temporal(t)
            t=torch.cat([t[:,1:],p[:,None]],1)
            if step in STEPS:
                torch.testing.assert_close(p,hats[:,STEPS.index(step)])

    @unittest.skipUnless(INDEX.exists(), "No prepared input cache")
    def test_source_integrity_and_separation(self):
        seen=set()
        for root,count in ((DEV,6),(TEST,6),(FRESH,4)):
            manifest=sources(root)
            self.assertEqual(len(manifest),count)
            for k,src in manifest.items():
                verify(root,k,src)
                self.assertNotIn(src["sha256"],seen)
                seen.add(src["sha256"])

    @unittest.skipUnless(all(p.exists() for p in (V2_FILE,WEIGHTS,WEIGHTS.parent/"local_head.pt")),
                         "Train the full model and its local control first")
    def test_control_has_no_backbone(self):
        local=load_local()
        self.assertEqual(sum(p.numel() for p in local.backbone.parameters()),0)
        pred=local.from_history(self.x)
        self.assertEqual(tuple(pred.shape),(len(self.x),3,512))
        self.assertTrue(torch.isfinite(pred).all())
        torch.testing.assert_close(local.predict_code(self.x,ablate=-2)[0],pred)
        self.assertFalse(torch.equal(pred,load().from_history(self.x)))

    @unittest.skipUnless(all(p.exists() for p in (V2_FILE,WEIGHTS,WEIGHTS.with_suffix(".ts"))),
                         "Train V2 and export the PWSN model first")
    def test_released_prefix_and_trace(self):
        trained=load()
        frames=torch.randint(0,256,(3,38,24,32,3),dtype=torch.uint8)
        pcm=torch.randint(-10000,10000,(3,38,400),dtype=torch.int16)
        z=trained.encode(frames,pcm).reshape(3,38,512)
        torch.testing.assert_close(z,self.v2.encode(frames,pcm).reshape_as(z),rtol=0,atol=0)
        pred=trained.from_history(z[:,:8])
        frames[:,8:]=0
        pcm[:,8:]=0
        torch.testing.assert_close(trained(frames[:,:8],pcm[:,:8]),pred,atol=5e-6,rtol=1e-4)
        self.assertFalse(torch.equal(pred[:,0],pred[:,1]))
        self.assertFalse(torch.equal(pred[:,1],pred[:,2]))
        const=z[:,:1].expand(-1,8,-1)
        torch.testing.assert_close(trained.from_history(const),const[:,:3])
        ts=torch.jit.load(str(WEIGHTS.with_suffix(".ts")),map_location="cpu").eval()
        torch.testing.assert_close(ts.from_history(z[:,:8]),pred,rtol=1e-4,atol=3e-6)
        for i in range(4):
            out=trained.predict_code(z[:,:8],ablate=i)
            self.assertTrue((out[3][:,i]==0).all())
            self.assertTrue((out[5][:,:,i]==0).all())
            self.assertTrue(torch.isfinite(out[0]).all())


if __name__=="__main__":
    unittest.main()
