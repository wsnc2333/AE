"""实验第二题 (1)(2)：复用指定仓库，训练 Decoder 并保存四阶段结果。"""
import argparse
import copy
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "pytorch-AdaIN"
sys.path.insert(0, str(REPO))
import net
from function import adaptive_instance_normalization


class ImageFolder(Dataset):
    def __init__(self, directory):
        self.paths = sorted(p for p in Path(directory).rglob("*")
                            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        if not self.paths:
            raise ValueError(f"No training images found: {directory}")
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)), transforms.RandomCrop(256), transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def batches(loader):
    # 每轮重新访问数据集和随机裁剪，不缓存上一轮的张量。
    while True:
        yield from loader


def milestone_steps(total):
    return sorted({round(total * ratio) for ratio in (0.1, 0.5, 0.8, 1.0)})


@torch.no_grad()
def save_stage(network, step, output, device, writer=None):
    transform = transforms.Compose([transforms.Resize(512), transforms.ToTensor()])
    images = []
    for path in (REPO / "input/content/cornell.jpg", REPO / "input/style/woman_with_hat_matisse.jpg"):
        with Image.open(path) as image:
            images.append(transform(image.convert("RGB")).unsqueeze(0).to(device))
    network.eval()
    target = adaptive_instance_normalization(network.encode(images[0]), network.encode(images[1]))
    result = network.decoder(target).clamp(0, 1).cpu()
    save_image(result, output / "figures" / f"stylized_{step:06d}.png")
    if writer is not None:
        writer.add_image("fixed_pair/stylized", result[0], step)
    network.train()


def comparison(output, steps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = [REPO / "input/content/cornell.jpg", REPO / "input/style/woman_with_hat_matisse.jpg"]
    paths += [output / "figures" / f"stylized_{step:06d}.png" for step in steps]
    titles = ["Content: Cornell", "Style: Matisse"] + [f"Iteration {step}" for step in steps]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, path, title in zip(axes.flat, paths, titles):
        with Image.open(path) as image:
            ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "figures/stages_comparison.png", dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content-dir", type=Path, required=True)
    parser.add_argument("--style-dir", type=Path, required=True)
    parser.add_argument("--vgg", type=Path, default=ROOT / "script2/models/vgg_normalised.pth")
    parser.add_argument("--max-iter", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--style-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume this script's checkpoints/last.pt in its original run directory")
    args = parser.parse_args()
    if args.max_iter < 10000:
        parser.error("The assignment requires max-iter >= 10000")
    if args.batch_size < 1 or args.workers < 0 or args.lr <= 0 or args.style_weight <= 0:
        parser.error("Invalid batch size, workers, learning rate or style weight")
    return args


def main():
    args = parse_args()
    if not args.vgg.is_file():
        raise FileNotFoundError(f"Download the repository's vgg_normalised.pth first: {args.vgg}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required by this training entry point")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(4)
    device = "cuda"
    vgg = copy.deepcopy(net.vgg)
    vgg.load_state_dict(torch.load(args.vgg, map_location="cpu", weights_only=True))
    # VGG 冻结；Decoder 随机初始化，只优化 Decoder 参数。
    decoder = copy.deepcopy(net.decoder)
    for layer in decoder.modules():
        if isinstance(layer, nn.Conv2d):
            layer.reset_parameters()  # 在设置随机种子后初始化。
    network = net.Net(nn.Sequential(*list(vgg.children())[:31]), decoder).to(device)
    network.train()
    optimizer = torch.optim.Adam(network.decoder.parameters(), lr=args.lr)
    content = ImageFolder(args.content_dir)
    style = ImageFolder(args.style_dir)
    if min(len(content), len(style)) < args.batch_size:
        raise ValueError("Each training set must have at least batch-size images")
    options = dict(batch_size=args.batch_size, num_workers=args.workers, shuffle=True,
                   drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)
    content_batches = batches(DataLoader(content, **options))
    style_batches = batches(DataLoader(style, **options))
    output = args.output_dir or ROOT / "runs" / datetime.now().strftime("adain_%Y%m%d_%H%M%S")
    start = 0
    if args.resume:
        output = args.resume.resolve().parent.parent
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        for key in ("max_iter", "batch_size", "lr", "style_weight", "seed"):
            if checkpoint["settings"][key] != getattr(args, key):
                raise ValueError(f"Resume requires the original --{key.replace('_', '-')}")
        for key in ("content_dir", "style_dir", "vgg"):
            if Path(checkpoint["settings"][key]).resolve() != getattr(args, key).resolve():
                raise ValueError(f"Resume requires the original {key}")
        network.decoder.load_state_dict(checkpoint["decoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["iteration"]
        # 去掉上次中断时已记录、但尚未保存到 checkpoint 的步骤。
        csv_path = output / "loss.csv"
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows([rows[0]] + [row for row in rows[1:] if row and int(row[0]) <= start])
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "checkpoints").mkdir()
        (output / "figures").mkdir()
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    settings.update(content_images=len(content), style_images=len(style),
                    implementation="pytorch-AdaIN", upstream_commit="47950d0e6656a95a80a4b105c4c0f58d38ef785c")
    (output / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    milestones = milestone_steps(args.max_iter)
    print(f"Content: {len(content)}; style: {len(style)}; stages: {milestones}", flush=True)
    print(f"Output: {output}", flush=True)
    with SummaryWriter(str(output / "tensorboard"), purge_step=start + 1 if start else None) as writer:
        with (output / "loss.csv").open("a", newline="", encoding="utf-8") as stream:
            log = csv.writer(stream)
            if not start:
                log.writerow(["iteration", "content_loss", "weighted_style_loss", "total_loss", "lr"])
            for iteration in range(start + 1, args.max_iter + 1):
                lr = args.lr / (1 + 5e-5 * (iteration - 1))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                loss_c, loss_s = network(next(content_batches).to(device), next(style_batches).to(device))
                weighted_s = args.style_weight * loss_s
                loss = loss_c + weighted_s
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at iteration {iteration}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                values = [loss_c.item(), weighted_s.item(), loss.item()]
                for tag, value in zip(("content", "weighted_style", "total"), values):
                    writer.add_scalar(f"loss/{tag}", value, iteration)
                log.writerow([iteration, *values, lr])
                if iteration == 1 or iteration % 100 == 0:
                    stream.flush()
                    print(f"[{iteration}/{args.max_iter}] content={values[0]:.4f} style={values[1]:.4f} total={values[2]:.4f}", flush=True)
                if iteration % 1000 == 0 or iteration in milestones:
                    states = {k: v.detach().cpu() for k, v in network.decoder.state_dict().items()}
                    torch.save(states, output / "checkpoints" / f"decoder_iter_{iteration}.pth")
                    temporary = output / "checkpoints/last.tmp"
                    torch.save(dict(decoder=states, optimizer=optimizer.state_dict(),
                                    iteration=iteration, settings=settings), temporary)
                    temporary.replace(output / "checkpoints/last.pt")
                if iteration in milestones:
                    save_stage(network, iteration, output, device, writer)
                    writer.flush()
    # 若在保存权重后、出图前中断，恢复运行后补齐对应阶段的图片。
    for step in milestones:
        if not (output / "figures" / f"stylized_{step:06d}.png").exists():
            network.decoder.load_state_dict(torch.load(output / "checkpoints" / f"decoder_iter_{step}.pth", map_location=device, weights_only=True))
            save_stage(network, step, output, device)
    comparison(output, milestones)


if __name__ == "__main__":
    main()
