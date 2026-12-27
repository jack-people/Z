"""Replay the promotion decision and rebuild the saved topology without importing artifacts."""
from hashlib import sha256
from pathlib import Path
import sys

import torch
from pwsn.model import DIM
from .data import DETAIL
from .experiment import decide
from .evolution import source
from .model import Stream
from .predict import load_best


@torch.no_grad()
def verify(folder):
    model,info = load_best(folder)
    search = info["search"]
    accepted,_ = decide(info["validation"])
    if info["accepted"]!=accepted:
        raise ValueError("Promotion does not match validation metrics")
    expected = search["candidate"] if accepted else search["parent"]
    if expected!=search["champion"] or expected!=getattr(model,"nodes",None):
        raise ValueError("Checkpoint topology does not match selection")
    for name,net in (("candidate",Stream(search["candidate"])),("champion",model)):
        path = folder/(name+".py")
        body = path.read_text(encoding="utf8")
        # Git on Windows can check out LF blobs as CRLF. Hash the canonical
        # source text, keeping the binary checkpoint check byte-for-byte.
        if sha256(body.encode("utf8")).hexdigest()!=search[name+"_sha256"] or body!=source(net):
            raise ValueError(f"Source mismatch: {name}")
        compile(body,str(path),"exec")
        ticks = torch.randn(1,16,DIM+48*DETAIL)
        if isinstance(net, Stream):
            net.eval()
            pred,_ = net(ticks)
            left,carry = net(ticks[:,:11])
            right,_ = net(ticks[:,4:],carry)
            torch.testing.assert_close(pred,torch.cat((left,right),1),atol=1e-5,rtol=1e-4)
        else:
            pred = net.from_history(ticks[:,:8,:DIM])
        if pred.shape[-2:]!=(3,DIM) or not torch.isfinite(pred).all():
            raise ValueError("Invalid forecast")
    print("Verified checkpoint, promotion, graph source and streaming behavior")


if __name__=="__main__":
    torch.set_num_threads(2)
    verify(Path(sys.argv[1]))
