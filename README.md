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

进入项目根目录，在分配到 NVIDIA GPU 的节点上运行初始化。需要 Python 3.10+ 和 Git。
脚本会在项目内创建或复用 `.venv`，不依赖系统 pip，也不需要 sudo。
若系统缺少 venv 或 ensurepip，脚本会从 PyPA 下载对应 Python 版本的 virtualenv.pyz 来创建环境。
首次安装依赖和 GPU 版 PyTorch 可能要下载数 GB 文件，请预留磁盘空间。

```bash
bash script2/setup_server.sh
# 如需在当前终端直接使用 python、pip 或 tensorboard，执行下一行
source .venv/bin/activate
# 单独复查环境
bash script2/check_server.sh --env-only
```

自检、下载、训练脚本会自动使用项目的 `.venv`，重新登录后也无需手动激活。
显式设置的 `PYTHON_BIN` 优先级最高。若之前导出过该变量，请先 `unset PYTHON_BIN`。
要指定创建环境所用的基础解释器，可只对初始化命令设置
`PYTHON_BIN=/path/to/python3 bash script2/setup_server.sh`。

脚本在虚拟环境内使用 uv 自动选择 PyTorch 与 torchvision 的安装源，已有可导入的
CUDA 版会保留。自动检测不到 GPU 时可能装到 CPU 版，最终 CUDA 自检将提示失败。
请检查 `nvidia-smi` 和 GPU 分配后重新运行初始化。若需指定后端，可用
`UV_TORCH_BACKEND=cu126 bash script2/setup_server.sh`，其中 cu126 仅为示例。
初始化还会恢复指定版本的 AdaIN 代码，不会下载训练数据或启动训练。

如果安装 NVIDIA 依赖时出现 `files.pythonhosted.org` 超时，在原目录直接重跑。
以下命令仅为本次安装指定 PyPI 镜像，保留原有虚拟环境和缓存。
GPU 版 torch 和 torchvision 仍由 uv 按驱动选择安装源。

```bash
PYPI_MIRROR=https://mirrors.aliyun.com/pypi/simple/ bash script2/setup_server.sh
# 备用镜像
PYPI_MIRROR=https://mirrors.cloud.tencent.com/pypi/simple/ bash script2/setup_server.sh
```

默认同时下载 2 个包，uv 读取超时为 300 秒。慢速网络可在命令前加
`UV_CONCURRENT_DOWNLOADS=1 UV_HTTP_TIMEOUT=600`。已缓存的完整包可复用，
中断的单个文件可能需要重新下载。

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
.venv/bin/python -m pip install -r script2/requirements-download.txt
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
.venv/bin/tensorboard --logdir runs --host 127.0.0.1 --port 6006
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
