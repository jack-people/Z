"""Create a portable offline PWSN release with re-evaluable data and hash checks."""
from hashlib import sha256
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED

from v2.data import BASE, CACHE, OUT as V2


def main():
    root = BASE/"runs/pwsn"
    files = [BASE / p for p in (
        "video.py", "requirements.txt", "fetch_real.py", "run_pwsn.cmd", "preview_pwsn.cmd", "test_pwsn.py",
        "test_mvp.py", "test_real.py", "test_v2.py", "model.py", "real_eval.py", "run.py",
        "PWSN模型说明.md", "runs/real/sources/sources.json",
        "v2/__init__.py", "v2/model.py", "v2/data.py", "v2/predict.py", "v2/train.py", "v2/fetch_test.py")]
    files.extend(sorted((BASE/"pwsn").glob("*.py")))
    files.append(BASE/"pwsn/viewer.html.in")
    files.extend(V2/p for p in ("sources/flirt.webm","sources/sources.json",
                                "video_v2.pt","video_v2.ts","evaluation.json"))
    files.extend(root/p for p in ("pwsn4.pt","pwsn4.ts","training.json","sources/sources.json",
        "PWSN对比演示.html","evaluation.json","errors.csv","comparison.npz",
        "control.json","local_head.pt","cache_index.json","example/forecast.npy",
        "example/state.npz","example/comparison.npz","example/forecast.json"))
    cache = json.loads((root/"cache_index.json").read_text(encoding="utf-8"))
    assert len(cache) == 16
    for k, info in cache.items():
        path = CACHE/(k+".npz")
        assert sha256(path.read_bytes()).hexdigest() == info["cache"]
        files.append(path)
    files = {p.relative_to(BASE).as_posix():p for p in files}
    doc=(BASE/"PWSN模型说明.md").read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)]+)\)",doc):
        if not link.startswith("https://"):
            assert link in files,link
    readme = ("解压后，直接在浏览器打开 runs/pwsn/PWSN对比演示.html。\n"
              "模型与实验见 PWSN模型说明.md。所有权重、输入缓存、误差与对照实验均已包含。\n"
              "预测需要 Python 环境和 requirements.txt 中的依赖。可将视频拖到 run_pwsn.cmd。\n"
              "默认输出为 runs/pwsn/latest/forecast.npy，三行对应未来 1、8、30 片。\n")
    output=BASE/"PWSN_4.zip"
    with ZipFile(output,"w",ZIP_DEFLATED,compresslevel=4) as z:
        z.writestr("PWSN_4/README.txt",readme.encode("utf-8-sig"))
        for name,path in files.items():
            z.write(path,"PWSN_4/"+name)
    with ZipFile(output) as z:
        assert z.testzip() is None
        for name,path in files.items():
            assert sha256(z.read("PWSN_4/"+name)).digest()==sha256(path.read_bytes()).digest()
        print(output,output.stat().st_size,"bytes",len(z.namelist()),"files, verified")
        print("SHA256",sha256(output.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
