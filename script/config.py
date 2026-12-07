from dataclasses import dataclass
import torch

@dataclass
class Config:
    # 数据
    data_dir: str = "./data"
    batch_size: int = 128
    num_workers: int = 2

    # 模型
    model_type: str = "conv"  # conv：卷积自编码器；fc：原全连接基线
    input_dim: int = 784      # 28*28
    latent_dim: int = 2       # 瓶颈维度为 2
    hidden_dims: tuple = (512, 256, 128)  # 仅全连接基线使用

    # 训练
    epochs: int = 80          # 最大轮数，配合提前停止
    lr: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 114514
    task: str = "reconstruct"  # reconstruct：普通重建；denoise：降噪
    noise_factor: float = 0.4
    eval_noise_seed: int = 2026  # 各轮评估使用固定噪声

    # 路径
    ckpt_dir: str = "./checkpoints"
    fig_dir: str = "./figures"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
