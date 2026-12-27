import unittest

import torch

from v2.model import VideoPredictor
from v2.train import pairs
from v2.data import OUT
from v2.predict import load_model


class VersionTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)
        cls.rgb = torch.randint(0,256,(19,24,32,3),dtype=torch.uint8)
        cls.pcm = torch.randint(-15000,15000,(19,400),dtype=torch.int16)
        cls.model = VideoPredictor().eval()
        cls.model.encoder.fit({"test":(cls.rgb,cls.pcm)})
        torch.nn.init.normal_(cls.model.temporal.net[-1].weight,std=.02)

    def test_embedding_is_fitted_and_reconstructs(self):
        enc = self.model.encoder
        z = enc(self.rgb,self.pcm)
        self.assertEqual(tuple(z.shape),(19,512))
        self.assertGreater(z.var(0).mean(),1e-5)
        for b in (enc.rgb_basis,enc.mel_basis):
            torch.testing.assert_close(b.T@b,torch.eye(b.shape[1]),atol=1e-5,rtol=1e-5)
        rgb,mel = enc.decode(z)
        self.assertEqual(rgb.shape,self.rgb.shape)
        self.assertEqual(tuple(mel.shape),(19,48))
        self.assertLess(float((rgb-self.rgb.float()/255).square().mean()),
                        float((self.rgb.float()/255).var()))

    def test_silence_and_polarity_invariance(self):
        enc = self.model.encoder
        silent = enc(self.rgb,torch.zeros_like(self.pcm))
        z = enc(self.rgb,self.pcm)
        self.assertEqual(silent[:,480:].abs().max(),0)
        torch.testing.assert_close(silent[:,:480],z[:,:480])
        torch.testing.assert_close(z,enc(self.rgb,-self.pcm))

    def test_constant_and_causal(self):
        m = self.model
        z = m.encode(self.rgb,self.pcm)
        x,y = pairs(z)
        self.assertTrue(torch.equal(x[:,-1],z[7:-1]))
        self.assertTrue(torch.equal(y,z[8:]))
        torch.testing.assert_close(m.temporal(z[:,None].expand(-1,8,-1)),z)
        r,p = self.rgb.clone(),self.pcm.clone()
        r[8:]=0
        p[8:]=0
        altered = m.encode(r,p)
        torch.testing.assert_close(m.temporal(x[:1]),m.temporal(pairs(altered)[0][:1]))
        torch.testing.assert_close(m(self.rgb[:8][None],self.pcm[:8][None]),m.temporal(x[:1]))

    @unittest.skipUnless((OUT/"video_v2.pt").exists() and (OUT/"video_v2.ts").exists(),
                         "Train and export V2 first")
    def test_export_matches_weights(self):
        model = load_model(OUT/"video_v2.pt")
        ts = torch.jit.load(str(OUT/"video_v2.ts"),map_location="cpu")
        r,a = self.rgb[:16].view(2,8,24,32,3),self.pcm[:16].view(2,8,400)
        torch.testing.assert_close(ts(r,a),model(r,a),atol=2e-6,rtol=1e-4)
        torch.testing.assert_close(ts.encode(self.rgb,self.pcm),model.encode(self.rgb,self.pcm))
        self.assertGreater(model.temporal.net[-1].weight.abs().sum(),0)


if __name__ == "__main__":
    unittest.main()
