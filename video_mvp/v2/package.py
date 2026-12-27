"""Assemble a self-contained model release without copying the machine's Python environment."""
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import re
from .data import BASE, OUT

def main():
    files = [BASE/n for n in ("video.py","requirements.txt","fetch_real.py","run_v2.cmd",
        "model.py","run.py","test_mvp.py","real_eval.py","test_real.py","test_v2.py","V2模型说明.md",
        "runs/real/audio_control.json","runs/real/sources/sources.json")]
    files += sorted((BASE/"v2").glob("*.py")) + [BASE/"v2/viewer.html.in"]
    files += [OUT/n for n in ("video_v2.pt","video_v2.ts","模型演示.html","evaluation.json",
        "training.json","development.json","balance.json","detail_preview.json","errors.csv",
        "holdout.npz","sources/flirt.webm","sources/sources.json","prediction/next.npy",
        "prediction/next.json","prediction/context.npz")]
    files = {p.relative_to(BASE).as_posix():p for p in files}
    doc = (BASE/"V2模型说明.md").read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)]+)\)",doc):
        if not link.startswith("https://"):
            assert link in files,link
    readme = ("先打开 V2模型说明.md 查看说明，或用浏览器打开 runs/v2/模型演示.html。\n"
              "Windows 下将视频拖到 run_v2.cmd。运行预测需要 Python、PyTorch、NumPy 和 PyAV。\n"
              "最终权重位于 runs/v2/video_v2.pt。\n")
    output = BASE/"VideoPredictor_V2.zip"
    with ZipFile(output,"w",ZIP_DEFLATED,compresslevel=5) as pack:
        pack.writestr("VideoPredictor_V2/README.txt",readme.encode("utf-8-sig"))
        for name,p in files.items():
            pack.write(p,"VideoPredictor_V2/"+name)
    with ZipFile(output) as pack:
        assert pack.testzip() is None
        for name,p in files.items():
            assert sha256(pack.read("VideoPredictor_V2/"+name)).digest()==sha256(p.read_bytes()).digest()
        print(output,output.stat().st_size,"bytes,",len(pack.namelist()),"files verified")


if __name__=="__main__":
    main()
