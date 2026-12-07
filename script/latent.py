"""实验第 (4) 问：二维编码分布、矩形范围内的均匀网格采样与解码。"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

if __package__:
    from .config import Config
    from .model import build_model
else:
    from config import Config
    from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("runs/ae_finetune_01/checkpoints/best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--quantiles", type=float, nargs=2, default=(0.01, 0.99),
                        help="Per-axis quantiles defining the sampling rectangle")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.grid_size < 2:
        parser.error("grid-size must be at least 2")
    if not 0 <= args.quantiles[0] < args.quantiles[1] <= 1:
        parser.error("quantiles must satisfy 0 <= lower < upper <= 1")
    return args


def load_autoencoder(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    metadata = checkpoint.get("config", {})
    run_config = path.parent.parent / "config.json"
    if not metadata and run_config.is_file():
        metadata = json.loads(run_config.read_text(encoding="utf-8")).get("config", {})
    if metadata.get("task", "reconstruct") != "reconstruct":
        raise ValueError("Question (4) requires the ordinary AE from question (2), not a denoising AE.")
    model_type = "conv" if state["encoder.0.weight"].ndim == 4 else "fc"
    cfg = Config(model_type=model_type, device=device)
    if model_type == "fc":
        weights = sorted(
            [(int(key.split(".")[1]), value) for key, value in state.items()
             if key.startswith("encoder.") and key.endswith(".weight")],
            key=lambda item: item[0],
        )
        cfg.input_dim = weights[0][1].shape[1]
        cfg.hidden_dims = tuple(weight.shape[0] for _, weight in weights[:-1])
        cfg.latent_dim = weights[-1][1].shape[0]
    else:
        cfg.latent_dim = state["encoder.7.weight"].shape[0]
    if cfg.latent_dim != 2:
        raise ValueError(f"Expected a 2D bottleneck, found {cfg.latent_dim} dimensions")
    model = build_model(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, model_type


def make_uniform_grid(codes, grid_size, quantiles):
    bounds = np.quantile(codes, quantiles, axis=0)
    if np.any(bounds[1] <= bounds[0]):
        raise ValueError("Latent codes do not span a nonzero rectangle")
    z1 = np.linspace(bounds[0, 0], bounds[1, 0], grid_size)
    # 高 z2 在上，低 z2 在下，与散点图坐标方向一致。
    z2 = np.linspace(bounds[1, 1], bounds[0, 1], grid_size)
    xx, yy = np.meshgrid(z1, z2)
    points = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float32)
    return bounds, z1, z2, points


def plot_distribution(codes, labels, bounds, points, output):
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.get_cmap("tab10")
    for digit in range(10):
        selected = labels == digit
        ax.scatter(codes[selected, 0], codes[selected, 1], s=5, alpha=0.45,
                   color=colors(digit), label=str(digit), rasterized=True)
    lower, upper = bounds
    ax.add_patch(Rectangle(lower, *(upper - lower), fill=False, edgecolor="black",
                           linewidth=1.5, linestyle="--", label="Sampling bounds"))
    ax.set(xlabel="$z_1$", ylabel="$z_2$", title=f"MNIST latent codes: {len(codes):,} test images")
    ax.legend(title="Digit / range", loc="upper left", bbox_to_anchor=(1.02, 1), markerscale=2)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(output / "latent_distribution.png", dpi=180)
    # 同一幅图放大到采样矩形，叠加等间距网格，清楚展示采样位置。
    ax.scatter(points[:, 0], points[:, 1], s=12, color="black", marker="+", linewidths=0.65)
    pad = (upper - lower) * 0.03
    ax.set(xlim=(lower[0] - pad[0], upper[0] + pad[0]),
           ylim=(lower[1] - pad[1], upper[1] + pad[1]),
           title=f"Uniform sampling: {len(points)} equally spaced latent coordinates")
    fig.savefig(output / "sampling_range.png", dpi=180)
    plt.close(fig)


def plot_decoded_grid(images, z1, z2, output):
    n = len(z1)
    canvas = images.reshape(n, n, 28, 28).transpose(0, 2, 1, 3).reshape(n * 28, n * 28)
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1, origin="upper", interpolation="nearest")
    ticks = np.unique(np.linspace(0, n - 1, min(n, 6)).round().astype(int))
    centers = ticks * 28 + 13.5
    ax.set_xticks(centers, [f"{z1[i]:.2f}" for i in ticks])
    ax.set_yticks(centers, [f"{z2[i]:.2f}" for i in ticks])
    ax.set(xlabel="$z_1$ (left to right)", ylabel="$z_2$ (bottom to top)",
           title=f"Decoder outputs from a {n} x {n} uniform latent grid")
    fig.tight_layout()
    fig.savefig(output / "sampled_digits.png", dpi=180)
    plt.close(fig)


@torch.inference_mode()
def main():
    args = parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_type = load_autoencoder(args.checkpoint, device)
    dataset = MNIST(args.data_dir, train=False, download=False, transform=ToTensor())
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    codes, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        encoded = model.encoder(images.flatten(1) if model_type == "fc" else images)
        codes.append(encoded.cpu().numpy())
        labels.append(targets.numpy())
    codes = np.concatenate(codes)
    labels = np.concatenate(labels)
    if codes.shape != (len(dataset), 2) or not np.isfinite(codes).all():
        raise ValueError("Invalid latent codes")
    bounds, z1, z2, points = make_uniform_grid(codes, args.grid_size, args.quantiles)
    decoded = []
    for chunk in torch.from_numpy(points).split(256):
        decoded.append(model.decoder(chunk.to(device)).reshape(-1, 28, 28).cpu().numpy())
    decoded = np.concatenate(decoded)
    if not np.isfinite(decoded).all():
        raise ValueError("Decoder produced non-finite values")
    output = args.output_dir or Path("runs") / datetime.now().strftime("latent_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    plot_distribution(codes, labels, bounds, points, output)
    plot_decoded_grid(decoded, z1, z2, output)
    np.savez_compressed(output / "latent_data.npz", codes=codes, labels=labels,
                        bounds=bounds, grid_points=points, decoded_images=decoded,
                        z1_values=z1, z2_values=z2)
    inside = ((codes >= bounds[0]) & (codes <= bounds[1])).all(axis=1)
    info = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "model_type": model_type, "dataset": "MNIST test", "encoded_images": len(dataset),
        "latent_dim": 2, "quantiles_per_axis": list(args.quantiles),
        "sampling_method": "equally spaced Cartesian grid, including both endpoints",
        "grid_size": args.grid_size, "sample_count": len(points),
        "z1_range": bounds[:, 0].tolist(), "z2_range": bounds[:, 1].tolist(),
        "z1_step": float(z1[1] - z1[0]), "z2_step": float(z2[0] - z2[1]),
        "encoded_images_inside_rectangle": int(inside.sum()),
        "fraction_inside_rectangle": float(inside.mean()),
        "grid_orientation": "z1 increases left to right; z2 increases bottom to top",
    }
    (output / "sampling_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"Output: {output.resolve()}")


if __name__ == "__main__":
    main()
