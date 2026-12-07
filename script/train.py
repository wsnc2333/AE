import torch
import sys
from tqdm import tqdm

if __package__:
    from .data import add_gaussian_noise
else:
    from data import add_gaussian_noise


def train_one_epoch(model, loader, optimizer, criterion, device, noise_factor=0.0):
    model.train()
    total_loss = 0.0
    for x, _ in tqdm(loader, desc="train", leave=False, disable=not sys.stderr.isatty()):
        x = x.to(device)  # 保留 [B, 1, 28, 28]，卷积需要空间结构。
        # 每批重新采样噪声；监督目标始终是干净原图 x。
        inputs = add_gaussian_noise(x, noise_factor) if noise_factor > 0 else x
        x_hat, _ = model(inputs)
        loss = criterion(x_hat, x)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)
