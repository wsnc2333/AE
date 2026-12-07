import torch
import matplotlib.pyplot as plt

if __package__:
    from .data import add_gaussian_noise
else:
    from data import add_gaussian_noise

@torch.no_grad()
def evaluate(model, loader, criterion, device, noise_factor=0.0, noise_seed=2026):
    model.eval()
    total_loss = 0.0
    # 重置独立发生器，使同一张图在各轮评估中获得相同噪声。
    generator = torch.Generator(device=device).manual_seed(noise_seed) if noise_factor > 0 else None
    for x, _ in loader:
        x = x.to(device)
        inputs = add_gaussian_noise(x, noise_factor, generator) if noise_factor > 0 else x
        x_hat, _ = model(inputs)
        total_loss += criterion(x_hat, x).item() * x.size(0)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def visualize_reconstruction(model, loader, device, save_path="recon.png",
                             noise_factor=0.0, noise_seed=2026):
    """数字 0–9 各一张；降噪任务展示原图、加噪图和重建图三行。"""
    model.eval()
    samples = {}
    for images, labels in loader:
        for image, label in zip(images, labels):
            digit = int(label.item())
            if 0 <= digit <= 9 and digit not in samples:
                samples[digit] = image.clone()
        if len(samples) == 10:
            break

    missing = sorted(set(range(10)) - samples.keys())
    if missing:
        raise ValueError(f"Cannot display digits 0-9: missing labels {missing}")

    n = 10
    x = torch.stack([samples[digit] for digit in range(n)])
    x = x.to(device)
    if noise_factor > 0:
        generator = torch.Generator(device=device).manual_seed(noise_seed)
        inputs = add_gaussian_noise(x, noise_factor, generator)
    else:
        inputs = x
    x_hat, _ = model(inputs)

    x     = x.cpu().view(n, 28, 28)
    x_hat = x_hat.cpu().view(n, 28, 28)

    rows = [("Original", x)]
    if noise_factor > 0:
        rows.append((f"Noisy ({noise_factor:g})", inputs.cpu().view(n, 28, 28)))
    rows.append(("Reconstructed", x_hat))
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 1.5, len(rows) * 1.5))
    for i in range(n):
        for row_index, (_, images) in enumerate(rows):
            axes[row_index, i].imshow(images[i], cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(str(i))
        for ax in axes[:, i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for row_index, (label, _) in enumerate(rows):
        axes[row_index, 0].set_ylabel(label)
    plt.tight_layout(); plt.savefig(save_path); plt.close()
