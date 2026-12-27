# 连续记忆模型的云端实验

[最新结果](https://github.com/jack-people/Z/tree/pwsn-lab) · [全部实验](https://github.com/jack-people/Z/commits/pwsn-lab/) · [运行记录](https://github.com/jack-people/Z/actions/workflows/pwsn.yml)

## 本地使用云端优胜模型

按[主说明](../../README.md)安装依赖。以下命令在已激活虚拟环境的 `video_mvp` 目录运行。首次只下载实验分支的最新提交，之后可用第二行更新。个人视频在本地解码。

```bat
git clone --depth 1 --single-branch --branch pwsn-lab https://github.com/jack-people/Z.git runs/lab/cloud
git -C runs/lab/cloud pull --ff-only
python -X utf8 -m lab.verify runs/lab/cloud
python -X utf8 -m lab.predict --video "D:\videos\sample.mp4"
```

程序核对 `latest.json` 中的 SHA-256 后加载同一版本的 `best.pt`。默认观察前 300 片，可用 `--limit` 指定 8 到 1800 片。输出在 `runs/lab/forecast/`，其中 `forecast.npy` 是最后一个观察点之后 1、8、30 片的三个 512 维向量，`forecast.json` 记录版本和时间。该实验有自己的权重格式，原始 `run_pwsn.cmd` 仍加载原版模型。

## 一轮实验怎样运行

1. [工作流](../../.github/workflows/pwsn.yml)在北京时间约 03:17、相关代码推到 main 或手动触发时运行。只使用公开原仓库的标准 Linux CPU，实验和发布分别限时 25 分钟、4 分钟，禁止并发覆盖。定时执行可能延迟。可以在 Actions 的 PWSN lab 页面选择 Disable workflow 暂停。
2. [片源](sources.py)来自 Wikimedia Commons 的 16 段公开实拍视频。每次都校验原文件摘要，缺失或变更会停止。每段只取前 300 片，各有 263 个可同时评估三种跨度的预测起点。按源视频划分 6 段训练、6 段验证、4 段复核。每轮从训练组拟合或复用同一套 V2 表示。首次拟合 V2 600 步并训练 PWSN-4 对照 500 步，之后从结果分支恢复固定对照。
3. [新模型](model.py)保留四组 256 维单元，每组维护三种状态。首个预测点用前八片启动，后续每个新时间片只更新一次，使用前 16 个状态进行寻址。分段反向传播边界只截断梯度，切换视频或重播时清空状态。每段视频保存一个临时特征分片，按需读取连续小批次。
4. [图像侧路](data.py)从同一帧等比缩放至 192×108 画布，池化时排除填充。用 12×16 子块、6×8 区域对比度和整体上下文补充原始 V2 表示。预测目标仍是原有 32×24 图像及音频的压缩特征。共享头结合历史变化、四邻域信息和可直接写入的残差。它输出特征预测，不生成高清视频。
5. [训练与选择](experiment.py)从上一轮最佳权重继续，每轮重新创建优化器，按上一轮验证集最弱的相对增益调整跨度权重。未晋级会变更学习率、分段长度、损失比例和训练轮数，也会尝试从固定对照重新初始化。首轮参照为重新训练的 PWSN-4。每轮重测现任与候选，按三个跨度的相对 MSE 降幅等权平均，至少提升 0.2% 且任一跨度退步不超过 0.5% 才晋级。未晋级时保留原权重。
6. 决定晋级后才复核。发布任务把摘要、完整指标、原始对照权重、最佳权重、候选和保留架构源码作为同一提交写入独立的 `pwsn-lab` 分支。旧版可按该分支的历史提交取回。仓库公开，云端重训得到的权重、日志和指标也公开。本机原始权重保持不变。

### 第四轮起的自主架构搜索

[架构生成器](evolution.py)读取上轮验证误差，确定相对简单基线最弱的跨度。它在共享预测头上增加一条残差路径。搜索可以增删层、替换运算和改变输入连接，训练时通过 PyTorch FX 编译新图。每轮从最近晋级的主干继承兼容参数。连续未晋级时也会从新结构开始。已有模型不含这条路径时仍可以直接加载。

[候选代码](https://github.com/jack-people/Z/blob/pwsn-lab/candidate.py)记录本轮实际训练的图。[优胜代码](https://github.com/jack-people/Z/blob/pwsn-lab/champion.py)与同一提交的 `best.pt` 配套。程序从检查点中的拓扑重建模块，不从结果分支导入可执行代码。查看 `latest.json` 的 `search` 可追溯父代、提案状态、实际结构、重试原因和代码摘要。`without_evolved` 用同一权重关闭该路径，估计新结构自身的贡献。

云端训练阶段只读代码。独立发布任务使用本次作业的 GitHub 令牌，内容写入权由工作流声明。发布脚本仅推送 `pwsn-lab` 的六个指定文件，禁止强推。它检查上一个提交未被修改，模型、源码和记录一并更新。发布前会重建网络、核对晋级决策和文件摘要，并比较整段和分段推理结果。遇到候选结构错误、非有限梯度等训练问题时，降低学习率、缩短反向传播片段并另选双层结构重试一次。重试失败、数据校验失败或发布冲突会中止本次更新。下次从最后成功的版本继续。该权限不会自动传递给独立的 ChatGPT 定时任务。

#### 架构提案协议

有仓库写权限的研发任务可向 [pwsn-proposals 分支](https://github.com/jack-people/Z/tree/pwsn-proposals) 根目录提交 `proposal.json`。仅接收下列结构，最大 2048 字节。`round` 填写 `pwsn-lab/latest.json` 中轮次加一。指定轮次开始时读取，其他时间不触发训练。

```json
{"round": 5, "nodes": [["gate", 1, 2], ["add", 4, 0], ["diff", 5, 3]]}
```

- 每行格式为 `[运算, 左输入, 右输入]`，共 2 至 5 行。运算可选 `add`、`diff`、`gate` 和 `product`，每次运算后接线性层和 tanh。
- 输入 0 至 3 分别表示最近一步变化、相对八片均值的变化、主干的跨度特征、当前内容。新层从 4 开始编号。左右输入均须指向不同的已存在节点，第二层起左输入必须为紧邻的上一层。
- 云端只接收上述数据，不执行提案分支上的脚本。无提案、轮次不符、结构无效或重复现任结构时，本轮由工作流自行生成候选。结构和新代码仍需通过相同的验证规则。复核数据不得用于生成提案。

### 第三轮起的分跨度校准

为减少中期和长期预测相互影响，候选模型分别学习三个跨度的混合权重。连续记忆模型每轮用六段训练视频的前 210 片更新参数，后 90 片只用于拟合三个四维权重向量。每段有 60 个校准起点。四个分量依次是连续记忆预测、保持 V2 输出、复制、八片均值。权重总和为 1，步长 0.05，连续记忆至少占 25%。验证和复核不参与校准。V2 和 PWSN-4 初始化已使用这些训练片段，因此校准分数不属于独立测试。权重见 `recipe.blend_stream_v2_copy_mean`，`without_blend` 显示去掉混合后的验证集成绩。

## 如何读报告

- `incumbent` 是本轮开始时的优胜者，`candidate` 是本轮挑战者。`v2_held` 将 V2 的一次输出沿用到三个时刻，`copy` 复制当前片，`mean8` 取最近八片均值。
- 验证集的 `without_*` 行在推理时分别关闭逐片记忆、高分辨率侧路、邻域写入、直接写入。同一权重下的消融可以提示依赖程度，不能替代独立重训对照。`latest.json` 包含音频、视觉和各片源 MSE，逐片源顺序见 `splits`。
- 已有版本的历史评测用过这些视频。反复测量同一组视频不构成新的盲测。训练和验证均使用小样本短片，且相邻窗口重叠，不能据此推断通用智能、长时理解或领先其他模型。
- GitHub Actions 负责预设范围内的自动实验。新的架构和数据集需要代码变更及单独的验证协议。不可用复核数据选择超参数或修改晋级规则。

## 本地复现实验

```bat
python -X utf8 -m lab.sources
python -X utf8 -m lab.data
python -X utf8 -m lab.experiment
python -X utf8 -m lab.predict --folder runs/lab/results --video runs/v2/sources/flirt.webm
```

本地若只有云端实验的下载缓存，最后一行可改用 `runs/lab/sources/flirt.webm`。首次执行 `lab.data` 后保留 `runs/lab/reference`，后续只重复 `lab.experiment`。不同实验可指定不同的 `--out` 目录。CPU 是云端对照设置，候选训练也可以用 `--device cuda`。

## 研究参考

跨段传递状态的设计可对照 [Transformer-XL](https://arxiv.org/abs/1901.02860) 的分段递归。空间信息迁移可参考 [Finn 等人的视频预测工作](https://arxiv.org/abs/1605.07157)。这里实现的是 PWSN 自身的门控记忆和相邻区域特征差分，两篇工作的实验结果不能直接拿来比较。
