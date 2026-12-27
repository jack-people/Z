import contextlib
import io
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch

from model import DIM, PAD, Predictor, VideoEmbedding, pairs, patch_batch
from run import main
from video import OVERLAP, RATE, SAMPLES, STEP, make_demo, read_video, unpack


def audio_fixture(path, rate=RATE, change_at_six=False):
    # Lossless PCM fixture. Each tick contains a distinct constant sample value.
    with av.open(str(path), "w") as f:
        v = f.add_stream("ffv1", rate=30)
        v.cctx.width, v.cctx.height, v.cctx.pix_fmt = 64, 48, "yuv420p"
        a = f.add_stream("pcm_s16le", rate=rate)
        a.cctx.layout = "mono"
        for i in range(12):
            value = i if i < 6 or not change_at_six else 16
            image = np.full((48, 64, 3), 15*value, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for pkt in v.encode(frame):
                f.mux(pkt)
            values = np.full((1, rate // 30), value*100, dtype=np.int16)
            audio = av.AudioFrame.from_ndarray(values, format="s16", layout="mono")
            audio.sample_rate = rate
            audio.pts = i * rate // 30
            audio.time_base = Fraction(1, rate)
            for pkt in a.encode(audio):
                f.mux(pkt)
        for stream in (v, a):
            for pkt in stream.encode():
                f.mux(pkt)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(11)

    def test_patch_boundaries_and_mask(self):
        inputs = [bytes(n) for n in (511, 512, 513)]
        ids = patch_batch(inputs)
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(ids.ne(PAD).any(-1).sum(-1).tolist(), [1, 1, 2])
        self.assertEqual(ids[0, 0, -1].item(), PAD)
        self.assertEqual(ids[1, 0, -1].item(), 0)
        m = VideoEmbedding().eval()
        with torch.no_grad():
            single = m(patch_batch(inputs[:1]))
            batch = m(ids)
            torch.testing.assert_close(batch[:1], single, atol=5e-6, rtol=1e-5)
            self.assertTrue(torch.isfinite(m(torch.full_like(ids, PAD))).all())
        m(ids).square().mean().backward()
        self.assertEqual(m.byte.weight.grad[PAD].abs().sum(), 0)
        self.assertGreater(m.project.weight.grad.abs().sum(), 0)

    def test_temporal_mask_blocks_future(self):
        m = Predictor(8).eval()
        # Nonzero head avoids a trivial pass due to the persistence initialization.
        torch.nn.init.normal_(m.out[1].weight, std=0.02)
        x = torch.randn(2, 8, DIM)
        changed = x.clone()
        changed[:, 5:] = torch.randn_like(x[:, 5:])
        with torch.no_grad():
            a, b = m(x), m(changed)
        torch.testing.assert_close(a[:, :5], b[:, :5])
        self.assertFalse(torch.equal(a[:, 5:], b[:, 5:]))

    def test_target_is_next_tick(self):
        z = torch.arange(10).view(-1, 1)
        x, y = pairs(z, 8)
        self.assertEqual(x.shape, (2, 8, 1))
        self.assertTrue(torch.equal(x[:, -1]+1, y))
        with self.assertRaises(ValueError):
            pairs(z[:8], 8)


class VideoTests(unittest.TestCase):
    def test_video_timing_and_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"短视频.mp4"
            make_demo(path, frames=24, phase=0, fps=24)
            clip = read_video(path)
            self.assertEqual(len(clip), 30)
            self.assertEqual(clip[-1].end, 1)
            self.assertEqual(clip[0].end, STEP + OVERLAP)
            self.assertTrue(all(s.frame_pts <= s.start for s in clip))
            self.assertTrue(all(s.frame_pts == Fraction((i*24)//30, 24)
                                for i, s in enumerate(clip)))
            self.assertEqual(read_video(path, 8), clip[:8])
            rgb, pcm = unpack(clip[0].payload)
            self.assertEqual((len(rgb), len(pcm)), (2304, 0))
            with self.assertRaises(ValueError):
                unpack(clip[0].payload[:-1])

    def test_audio_in_unified_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rate in [RATE, 44100, 48000]:
                with self.subTest(rate=rate):
                    path = Path(tmp)/"音画.mkv"
                    audio_fixture(path, rate)
                    clip = read_video(path, 10)
                    self.assertEqual(len(clip), 10)
                    for s in clip:
                        rgb, pcm = unpack(s.payload)
                        samples = np.frombuffer(pcm, dtype="<i2")
                        self.assertEqual(len(rgb), 2304)
                        self.assertEqual(samples.shape, (SAMPLES,))
                        self.assertAlmostEqual(int(samples[SAMPLES//2]), s.index*100, delta=1)
                    self.assertEqual(read_video(path, 5), clip[:5])

    def test_changing_future_audio_and_video_cannot_change_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"base.mkv", Path(tmp)/"changed.mkv"
            audio_fixture(a, 48000)
            audio_fixture(b, 48000, change_at_six=True)
            before, after = read_video(a, 10), read_video(b, 10)
            self.assertNotEqual(before[7].payload, after[7].payload)
            for i in range(6):
                self.assertTrue(before[i].payload == after[i].payload, f"leak at tick {i}")

    def test_train_and_predict_with_audio(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            a, b = root/"训练.mkv", root/"验证.mkv"
            audio_fixture(a, 48000)
            audio_fixture(b, 44100, change_at_six=True)
            common = ["--device", "cpu", "--out", str(root)]
            args = ["run.py", "train", "--video", str(a), "--valid", str(b), "--steps", "2"]
            with patch("sys.argv", args + common):
                main()
            args = ["run.py", "predict", "--checkpoint", str(root/"model.pt"),
                    "--video", str(b), "--limit", "8"]
            with patch("sys.argv", args + common):
                main()
            prediction = np.load(root/"next.npy")
            self.assertEqual(prediction.shape, (DIM,))
            with np.load(root/"validation.npz") as data:
                np.testing.assert_allclose(prediction, data["prediction"][0], atol=2e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
