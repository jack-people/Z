"""Vary one part of the payload at a time without changing byte count or patch count."""
from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
import torch

from fetch_real import ROOT
from model import VideoEmbedding, embed
from real_eval import OUT, DEMO, LENGTH, CONTEXT, mse
from run import write_json
from video import read_video, pack, unpack


def main():
    metrics = json.loads((OUT/"metrics.json").read_text(encoding="utf-8"))
    assert metrics["demo_sha256"] == sha256(DEMO.read_bytes()).hexdigest()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = VideoEmbedding().eval().requires_grad_(False)
    enc.load_state_dict(torch.load(DEMO, map_location="cpu", weights_only=True)["encoder"])
    enc.to(device)
    variants = ("fixed_audio", "fixed_rgb")
    references = [0, LENGTH//2, LENGTH-1]
    result = {}
    for name, meta in metrics["clips"].items():
        if not meta["audio"]:
            continue
        path = ROOT/(name+".webm")
        assert sha256(path.read_bytes()).hexdigest() == meta["sha256"]
        start = meta["first_tick"]
        window = read_video(path, limit=start+LENGTH)[start:]
        rgb, pcm = zip(*(unpack(s.payload) for s in window))
        assert len(window) == LENGTH and all(pcm)

        def drift(clip):
            z = embed(enc, clip, device).cpu().numpy()
            return float(mse(z[CONTEXT:], z[CONTEXT-1:-1]).mean(dtype=np.float64))

        actual = drift(window)
        np.testing.assert_allclose(actual, meta["native"]["all"]["copy"], atol=1e-6)
        rows = {"native": actual}
        for mode in variants:
            values = []
            for ref in references:
                modified = [replace(s, payload=pack(rgb[ref if mode=="fixed_rgb" else i],
                                                    pcm[ref if mode=="fixed_audio" else i]))
                            for i, s in enumerate(window)]
                assert all(len(x.payload) == len(y.payload) for x, y in zip(modified, window))
                values.append(drift(modified))
            rows[mode] = float(np.mean(values))
            rows[mode+"_by_reference"] = values
        result[name] = rows
        print(name, rows, flush=True)
    means = {k: float(np.mean([v[k] for v in result.values()])) for k in ("native", *variants)}
    print(means)
    write_json(OUT/"audio_control.json", dict(references=references, clips=result, means=means))


if __name__ == "__main__":
    main()
