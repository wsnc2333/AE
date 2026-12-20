# AutoCoder

神经网络与深度学习实验三。`script/` 是 MNIST 自编码器、降噪和隐空间采样代码；
`script2/` 是 AdaIN 图像风格迁移及服务器准备脚本。两部分代码均保留在 Git 中。

## Git 同步范围

提交源码、实验 PDF、依赖清单和服务器脚本。数据集、模型权重、训练结果、日志、
Python 缓存、虚拟环境、编辑器配置和 Kaggle 凭据由 `.gitignore` 排除。
数据应放在 `data/`、`datasets/` 或仓库外的数据盘。

`pytorch-AdaIN/` 是独立克隆的上游仓库，不作为嵌套 Git 仓库提交。
服务器执行 `python3 script2/server.py setup-code` 后，会恢复指定版本：
`47950d0e6656a95a80a4b105c4c0f58d38ef785c`。
上游：https://github.com/naoto0804/pytorch-AdaIN
无需手动复制它，也不要删除它的 `.git` 目录。

## Linux 服务器准备

克隆本项目、进入项目根目录并激活服务器已有的 Python 环境。
需要 Python 3.10+、NVIDIA GPU，以及相互匹配的 GPU 版 PyTorch / torchvision。
优先使用服务器平台预装的 PyTorch 环境。
所有服务器脚本优先使用显式指定的 `PYTHON_BIN`，其次检查已激活的虚拟环境，再依次查找
`python3` 和 `python`。只有 `python3` 命令的 Ubuntu 也可以直接运行。
若要指定解释器，可先执行 `export PYTHON_BIN=/实际环境路径/bin/python`。
以下脚本安装辅助依赖、恢复上游代码，并检查环境；不会替换 torch / torchvision，也不会训练。

```bash
bash script2/setup_server.sh
# 或只检查环境：
bash script2/check_server.sh --env-only
```

自检涵盖依赖版本、CUDA 可用性、显存、GPU 前向/反向运算、torchvision 原生算子和 TensorBoard。
失败会返回非零退出码；若 CUDA 不可用，先解决服务器驱动或 PyTorch 安装问题。

## 下载数据与权重

请将 `/data/adain` 换成服务器实际可写的数据盘路径。
下载和解压需要同时容纳压缩包及图片；先检查空间，脚本不会自动删除压缩包。

```bash
export DATA_ROOT=/data/adain
# 约 80 MB，保存到 script2/models/。
bash script2/download_server.sh vgg
# 图片 ZIP 约 13.5 GB，下载并解压；无需目标检测标注。
bash script2/download_server.sh coco --data-root "$DATA_ROOT"
```

WikiArt 两种方式任选一种。
若已有从 https://www.kaggle.com/datasets/steubk/wikiart 下载的 ZIP：

```bash
bash script2/download_server.sh wikiart --data-root "$DATA_ROOT" --archive /data/wikiart.zip
```

或者安装 Kaggle 客户端、按其提示配置自己的认证，再运行：

```bash
"${PYTHON_BIN:-python3}" -m pip install -r script2/requirements-download.txt
bash script2/download_server.sh wikiart --data-root "$DATA_ROOT"
```

不要把 Kaggle token 或 `kaggle.json` 提交到仓库。
COCO / VGG 的 `.part` 文件支持中断后重跑续传；WikiArt 下载交给 Kaggle 客户端处理。
WikiArt 分类子目录可以保留，训练会递归读取。

预期目录：

```text
/data/adain/
  train2014/       # COCO 图片
  wikiart/         # WikiArt 图片，可含子目录
  downloads/      # 原始压缩包
```

下载完成后检查所有训练材料：

```bash
bash script2/check_server.sh --data-root "$DATA_ROOT"
# 可选：解码检查所有图片，耗时较长。
bash script2/check_server.sh --data-root "$DATA_ROOT" --full-images
```

自检验证上游版本、指定测试图、VGG 权重加载、图片数量和可读性。
默认每套数据只解码前 20 张，不代表已经排除所有损坏图片。

## 训练与结果

准备、自检和下载命令均不开始训练。准备完成后再运行：

```bash
export DATA_ROOT=/data/adain
bash script2/train_server.sh
```

默认 batch size 为 4，训练 10000 步；显存不足可用 `BATCH_SIZE=2`。
每 1000 步保存模型及 `last.pt`，在 1000、5000、8000、10000 步生成指定图片的结果。
建议在 tmux 会话中运行，SSH 断开后训练仍可继续：

```bash
tmux new -s adain
export DATA_ROOT=/data/adain
bash script2/train_server.sh
# Ctrl+B，再按 D 离开；tmux attach -t adain 可重新进入。
```

输出保存在 `runs/adain_日期_时间/`，包括 `checkpoints/`、`figures/`、`tensorboard/`、`loss.csv`。
完成后 `figures/stages_comparison.png` 包含输入图和四个训练阶段的结果。

```bash
tensorboard --logdir runs --host 127.0.0.1 --port 6006
# 自己的电脑另开终端，用实际服务器地址建立隧道：
ssh -L 6006:127.0.0.1:6006 user@server
# 本机浏览器打开 http://127.0.0.1:6006
```

断点恢复需要保持数据路径、batch size、学习率、种子、最大迭代次数与原运行相同：

```bash
bash script2/train_server.sh --resume runs/adain_日期_时间/checkpoints/last.pt
```

恢复模型与优化器状态，但数据打乱及随机裁剪不会逐位复现中断前的随机状态。
服务器生成的数据、权重和结果不通过 Git 回传，请使用 scp、rsync 或平台下载功能取回。
