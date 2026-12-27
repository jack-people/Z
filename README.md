# Z · PWSN-4 视频预测

PWSN-4 读取 8 个连续的视听时间片，一次输出未来 1、8、30 片的三个 512 维向量。每秒采样 30 片，对应约 33 毫秒、267 毫秒和 1 秒。每个时间片由 480 维画面特征和 32 维音频特征组成。

四个独立的 256 维单元接收相同的历史输入，分别维护短、中、长期状态。经过一轮单元间交互和动态融合后，共享预测头根据目标时刻修正 V2 的时序滤波结果。

[主干和预测头](video_mvp/pwsn/model.py) · [训练](video_mvp/pwsn/train.py) · [视频推理](video_mvp/pwsn/predict.py) · [实拍评测](video_mvp/pwsn/evaluate.py) · [完整实验说明](video_mvp/PWSN模型说明.md)

## 云端连续记忆实验

[查看最新结果与权重](https://github.com/jack-people/Z/tree/pwsn-lab) · [运行记录与手动触发](https://github.com/jack-people/Z/actions/workflows/pwsn.yml) · [评测规则、模型下载和本地试用](video_mvp/lab/README.md)

云端实验保留四单元主干，增加跨片段记忆、192×108 图像细节和邻域预测。每天北京时间约 03:17 计划运行一轮，结果单独写入 `pwsn-lab` 分支。下文的原始 PWSN-4 和这组实验使用不同长度的视频，分数请在各自的实验内比较。

## 从源码开始

仓库包含源码、测试、数据获取脚本和实验报告。报告中指向 `runs/` 的权重、样片和离线回放属于本地生成文件。下列命令从仓库根目录开始，在 Windows CMD 中执行，测试环境使用 Python 3.12。

```bat
cd video_mvp
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -X utf8 -m unittest -v
```

没有权重和缓存时，测试会跳过依赖这些文件的项目，仍可检查主干梯度、并行参数、预测标签对齐和因果性。以下操作均在已激活环境的 `video_mvp` 目录执行。重新训练或评估会更新 `runs/` 下的同名结果。

### 训练和预测

先获取 6 段训练视频，拟合 V2 的编码器和单步预测器，再训练四单元主干。下载脚本需要联网，视频源由 [训练清单](video_mvp/fetch_real.py) 定义。模型自动选择 CUDA 或 CPU。

```bat
python -X utf8 fetch_real.py
python -X utf8 -m v2.data
python -X utf8 -m v2.train
python -X utf8 -m v2.predict --export
python -X utf8 -m pwsn.train
python -X utf8 -m pwsn.predict --export
python -X utf8 -m pwsn.predict --video runs/real/sources/train.webm --limit 180
```

预测自己的视频时，替换最后一行的路径，或把视频拖到 [run_pwsn.cmd](video_mvp/run_pwsn.cmd)。默认输出 `runs/pwsn/latest/forecast.npy` 的形状为 `[3,512]`。同行的 `forecast.json` 记录预测时刻，`state.npz` 保存历史向量、世界状态与融合权重。

### 复现实拍评估和离线回放

获取 [V2 的 6 段测试视频](video_mvp/v2/fetch_test.py) 和 [4 段新增视频](video_mvp/pwsn/fetch.py)。评估使用相同的历史输入，递归运行 V2 时只追加模型自身的预测。

```bat
python -X utf8 -m v2.fetch_test
python -X utf8 -m v2.data --test
python -X utf8 -m pwsn.fetch
python -X utf8 -m pwsn.data_checks
python -X utf8 -m v2.evaluate
python -X utf8 -m pwsn.evaluate
python -X utf8 -m pwsn.control
python -X utf8 -m pwsn.predict --video runs/v2/sources/flirt.webm --limit 180 --compare --out runs/pwsn/example
python -X utf8 -m pwsn.review
python -X utf8 -m unittest -v
```

在浏览器打开 `runs/pwsn/PWSN对比演示.html` 即可逐片查看预测。执行 `python -X utf8 -m pwsn.package` 可生成带权重和输入缓存的本地离线包。

## 实验结论

10 段实拍视频共提供 8,400 组重叠窗口。下表为 PWSN-4 的均方误差相对不同参照的降幅，正值表示误差更低。

| 预测跨度 | V2 单步或递归 | 保持 V2 单步输出 | 复制最后一片 | 8 片均值 |
|---|---:|---:|---:|---:|
| 33 毫秒 | −1.19% | −1.19% | +18.18% | +67.99% |
| 267 毫秒 | +13.52% | +2.21% | +7.23% | +20.67% |
| 1 秒 | +99.89% | +0.75% | +2.41% | +2.03% |

V2 递归到 1 秒时，约 1% 的窗口贡献了 78.6% 的总误差。独立训练的[无主干对照模型](video_mvp/pwsn/control.py)在三个跨度的总体误差都更低。本轮结果支持直接进行多跨度预测，尚未证明四单元主干能额外提高准确度。

早期版本详见 [V2 单步模型](video_mvp/V2模型说明.md) 和 [V1 实拍验证](video_mvp/实拍验证报告.md)。
