# MNIST 自编码器：保留全连接基线，默认使用二维瓶颈的卷积版本。

from torch import nn

class DeepAutoencoder(nn.Module):
    def __init__(self, input_dim=784, hidden_dims=(512, 256, 128), latent_dim=2):
        super().__init__()
        # 编码器：784 -> 512 -> 256 -> 128 -> latent
        enc_layers, prev = [], input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.ReLU(inplace=True)]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # 解码器：latent -> 128 -> 256 -> 512 -> 784
        dec_layers, prev = [], latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.ReLU(inplace=True)]
            prev = h
        # 输出层用 Sigmoid，配合输入归一化到 [0,1]
        dec_layers += [nn.Linear(prev, input_dim), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        # 同时兼容旧的 [B, 784] 输入和数据集的 [B, 1, 28, 28] 输入。
        z = self.encoder(x.flatten(1))
        x_hat = self.decoder(z).reshape_as(x)
        return x_hat, z


class ConvAutoencoder(nn.Module):
    """所有重建信息都经过二维编码，不使用跨越瓶颈的跳跃连接。"""

    def __init__(self, latent_dim=2):
        super().__init__()
        # [B, 1, 28, 28] -> [B, 32, 14, 14] -> [B, 64, 7, 7] -> [B, 2]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, latent_dim),
        )
        # 解码器可以直接接收采样得到的 [B, 2] latent code。
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64 * 7 * 7),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (64, 7, 7)),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def build_model(cfg):
    if cfg.model_type == "conv":
        return ConvAutoencoder(latent_dim=cfg.latent_dim)
    if cfg.model_type == "fc":
        return DeepAutoencoder(cfg.input_dim, cfg.hidden_dims, cfg.latent_dim)
    raise ValueError(f"Unknown model type: {cfg.model_type}")



if __name__ == "__main__":
    # 支持 python script/model.py 和 python -m script.model。
    if __package__:
        from .config import Config
    else:
        from config import Config

    cfg = Config()
    model_construction = build_model(cfg)
    # 将终端打印的网络结构
    print(model_construction)
