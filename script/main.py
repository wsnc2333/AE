import argparse
import csv
import json
import random
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

if __package__:
    from .config import Config
    from .data import get_training_loaders
    from .model import build_model
    from .train import train_one_epoch
    from .evaluate import evaluate, visualize_reconstruction
else:
    from config import Config
    from data import get_training_loaders
    from model import build_model
    from train import train_one_epoch
    from evaluate import evaluate, visualize_reconstruction


def parse_args():
    parser = argparse.ArgumentParser(description="Train or fine-tune the 2D MNIST autoencoder")
    parser.add_argument("--task", choices=("reconstruct", "denoise"), default="reconstruct")
    parser.add_argument("--noise-factor", type=float, default=0.4, help="Gaussian noise scale for denoising")
    parser.add_argument("--model", choices=("conv", "fc"), help="Architecture (default: fc for denoise, Config.model_type otherwise)")
    parser.add_argument("--resume", type=Path, help="Existing best.pt weights or full last.pt checkpoint")
    parser.add_argument("--epochs", type=int, help="Maximum additional epochs (default: Config.epochs)")
    parser.add_argument("--lr", type=float, help="Override learning rate (fine-tuning default: 0.0003)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, help="New output directory; default: runs/<ae_or_dae>_<model>_<timestamp>")
    args = parser.parse_args()
    if (args.epochs is not None and args.epochs < 1) or args.patience < 1 or args.num_workers < 0:
        parser.error("epochs/patience must be positive; num-workers must be nonnegative")
    if args.lr is not None and args.lr <= 0:
        parser.error("lr must be positive")
    if not 0 < args.noise_factor < float("inf"):
        parser.error("noise-factor must be finite and positive")
    return args


def main():
    args = parse_args()
    cfg = Config()
    cfg.num_workers = args.num_workers
    cfg.task = args.task
    cfg.noise_factor = args.noise_factor
    cfg.model_type = args.model or ("fc" if cfg.task == "denoise" else cfg.model_type)
    cfg.epochs = args.epochs if args.epochs is not None else cfg.epochs
    cfg.lr = args.lr if args.lr is not None else (3e-4 if args.resume else cfg.lr)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    model = build_model(cfg).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, threshold=1e-4,
        threshold_mode="abs", min_lr=1e-6,
    )
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=cfg.device, weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        # 旧文件没有结构元数据，用第一层权重区分 Conv2d 与 Linear。
        first_weight = state_dict.get("encoder.0.weight")
        checkpoint_type = "conv" if first_weight is not None and first_weight.ndim == 4 else "fc"
        if checkpoint_type != cfg.model_type:
            raise ValueError(
                f"Checkpoint uses {checkpoint_type}, but selected model is {cfg.model_type}. "
                f"Use --model {checkpoint_type} to resume it, or omit --resume to train a new {cfg.model_type} model."
            )
        previous_task = checkpoint.get("config", {}).get("task", "reconstruct")
        if "model_state_dict" in checkpoint and previous_task == cfg.task:
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_epoch = checkpoint["epoch"]
            if args.lr is not None:
                for group in optimizer.param_groups:
                    group["lr"] = args.lr
            print(f"Resumed model, optimizer and scheduler at epoch {start_epoch}.", flush=True)
        else:
            model.load_state_dict(state_dict)
            print("Loaded model weights; starting a new optimizer. Epochs count from this run.", flush=True)

    prefix = "dae" if cfg.task == "denoise" else "ae"
    output = args.output_dir or Path("runs") / datetime.now().strftime(f"{prefix}_{cfg.model_type}_%Y%m%d_%H%M%S_%f")
    # 每次运行单独保存，避免覆盖旧权重和报告用图。
    output.mkdir(parents=True, exist_ok=False)
    ckpt_dir = output / "checkpoints"
    fig_dir = output / "figures"
    ckpt_dir.mkdir()
    fig_dir.mkdir()
    train_loader, val_loader, test_loader = get_training_loaders(cfg)

    cfg.lr = optimizer.param_groups[0]["lr"]
    settings = {"config": asdict(cfg), "resume": str(args.resume) if args.resume else None,
                "patience": args.patience, "validation_size": len(val_loader.dataset)}
    (output / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(model, flush=True)
    print(f"Device: {cfg.device}; output: {output.resolve()}", flush=True)
    criterion = nn.BCELoss()
    noise_factor = cfg.noise_factor if cfg.task == "denoise" else 0.0
    eval_options = dict(noise_factor=noise_factor, noise_seed=cfg.eval_noise_seed)
    print(f"Task: {cfg.task}; noise factor: {noise_factor}; target: clean image", flush=True)
    baseline_val = evaluate(model, val_loader, criterion, cfg.device, **eval_options)
    baseline_test = evaluate(model, test_loader, criterion, cfg.device, **eval_options)
    visualize_reconstruction(model, test_loader, cfg.device, save_path=fig_dir / "before.png", **eval_options)
    best = baseline_val
    best_epoch = start_epoch
    torch.save(model.state_dict(), ckpt_dir / "best.pt")
    print(f"Baseline: validation BCE={baseline_val:.6f}, test BCE={baseline_test:.6f}", flush=True)

    history = []
    stale_epochs = 0
    for epoch in range(start_epoch + 1, start_epoch + cfg.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, cfg.device, noise_factor=noise_factor)
        va_loss = evaluate(model, val_loader, criterion, cfg.device, **eval_options)
        scheduler.step(va_loss)
        # 最优权重保留任何下降；提前停止忽略小于 1e-5 的抖动。
        significant_improvement = va_loss < best - 1e-5
        if va_loss < best:
            best = va_loss
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
        stale_epochs = 0 if significant_improvement else stale_epochs + 1
        history.append({"epoch": epoch, "train_bce": tr_loss, "validation_bce": va_loss, "lr": lr})
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch, "config": asdict(cfg),
        }, ckpt_dir / "last.pt")
        print(f"[{epoch}] train={tr_loss:.6f} val={va_loss:.6f} lr={lr:.2g} best={best:.6f}", flush=True)
        if stale_epochs >= args.patience:
            print(f"Early stopping: {args.patience} epochs without meaningful improvement.", flush=True)
            break

    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=cfg.device, weights_only=True))
    final_test = evaluate(model, test_loader, criterion, cfg.device, **eval_options)
    result_name = "denoise.png" if cfg.task == "denoise" else "recon.png"
    visualize_reconstruction(model, test_loader, cfg.device, save_path=fig_dir / result_name, **eval_options)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([h["epoch"] for h in history], [h["train_bce"] for h in history], label="Train")
    ax.plot([h["epoch"] for h in history], [h["validation_bce"] for h in history], label="Validation")
    ax.axhline(baseline_val, color="gray", linestyle="--", label="Initial validation")
    ax.set(xlabel="Epoch (additional for legacy weights)", ylabel="BCE per pixel")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "loss.png", dpi=150)
    plt.close(fig)
    metrics = {"baseline_validation_bce": baseline_val, "best_validation_bce": best,
               "baseline_test_bce": baseline_test, "final_test_bce": final_test,
               "best_epoch": best_epoch, "epochs_run": len(history),
               "test_bce_reduction_percent": 100 * (baseline_test - final_test) / baseline_test}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
