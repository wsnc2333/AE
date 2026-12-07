"""Server preparation only: check environment, restore upstream code, download assets.

Never starts training. Run from any working directory with Python >= 3.10.
"""
import argparse
import importlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "pytorch-AdaIN"
UPSTREAM = "https://github.com/naoto0804/pytorch-AdaIN.git"
REVISION = "47950d0e6656a95a80a4b105c4c0f58d38ef785c"
VGG = ROOT / "script2/models/vgg_normalised.pth"
VGG_URL = "https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth"
COCO_URL = "http://images.cocodataset.org/zips/train2014.zip"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run(command):
    subprocess.run([str(item) for item in command], check=True)


def revision():
    return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()


def setup_code():
    if not shutil.which("git"):
        raise RuntimeError("git is required")
    if REPO.exists():
        if not (REPO / ".git").exists():
            raise RuntimeError(f"{REPO} exists without Git metadata; refusing to overwrite it")
        if revision() != REVISION:
            raise RuntimeError("Existing upstream checkout has a different revision; it was left unchanged")
        print(f"[OK] Upstream already at {REVISION}")
    else:
        run(["git", "clone", "--no-checkout", UPSTREAM, REPO])
        run(["git", "-C", REPO, "checkout", "--detach", REVISION])
        print(f"[OK] Cloned upstream at {REVISION}")


def download_file(url, destination, expected_size):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != expected_size:
            raise RuntimeError(f"Unexpected existing file size: {destination}; refusing to overwrite")
        print(f"[OK] Already downloaded: {destination}")
        return
    if not shutil.which("curl"):
        raise RuntimeError("curl is required for resumable downloads")
    partial = destination.with_name(destination.name + ".part")
    run(["curl", "-fL", "-C", "-", "--connect-timeout", "30", url, "-o", partial])
    if partial.stat().st_size != expected_size:
        raise RuntimeError(f"Incomplete download kept at {partial}; rerun the command to resume")
    partial.replace(destination)
    print(f"[OK] Downloaded: {destination}")


def extract_zip(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    resolved = target.resolve()
    with zipfile.ZipFile(archive) as source:
        # Check paths before extracting. Opening each member during extraction checks CRCs.
        for item in source.infolist():
            if not (target / item.filename).resolve().is_relative_to(resolved):
                raise RuntimeError(f"Unsafe archive path: {item.filename}")
        for index, item in enumerate(source.infolist(), 1):
            source.extract(item, target)
            if index % 5000 == 0:
                print(f"Extracted {index} entries", flush=True)
    print(f"[OK] Extracted to {target}")


def download(args):
    if args.asset == "vgg":
        download_file(VGG_URL, VGG, 80102481)
        return
    data_root = args.data_root.resolve()
    archives = data_root / "downloads"
    archives.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(data_root).free / 1024 ** 3
    print(f"Data root: {data_root}; free space: {free:.1f} GiB", flush=True)
    if args.asset == "coco":
        archive = archives / "train2014.zip"
        # The image ZIP itself is about 12.6 GiB; extraction needs additional space.
        download_file(COCO_URL, archive, 13510573713)
        extract_zip(archive, data_root)
    else:
        archive = args.archive
        if archive is None:
            archive = archives / "wikiart.zip"
            if not archive.exists():
                if not shutil.which("kaggle"):
                    raise RuntimeError("Install script2/requirements-download.txt and configure your own Kaggle authentication, or supply --archive /path/wikiart.zip")
                # Authentication is supplied by the user's environment; never print credentials.
                run(["kaggle", "datasets", "download", "-d", "steubk/wikiart", "-p", archives])
        if not archive.is_file():
            raise FileNotFoundError(f"WikiArt ZIP not found: {archive}")
        extract_zip(archive, data_root / "wikiart")


def check(args):
    failures = []

    def report(ok, message):
        print(f"[{'OK' if ok else 'FAIL'}] {message}", flush=True)
        if not ok:
            failures.append(message)

    report(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]}: {sys.executable}")
    modules = {}
    for name in ("torch", "torchvision", "numpy", "PIL", "matplotlib", "tensorboard", "tqdm"):
        try:
            modules[name] = importlib.import_module(name)
            report(True, f"{name}: {getattr(modules[name], '__version__', 'available')}")
        except Exception as exc:
            report(False, f"{name} import failed: {type(exc).__name__}: {exc}")
    torch = modules.get("torch")
    if torch is not None:
        report(torch.cuda.is_available(), f"CUDA available={torch.cuda.is_available()}, PyTorch CUDA={torch.version.cuda}")
        if torch.cuda.is_available():
            try:
                properties = torch.cuda.get_device_properties(0)
                print(f"GPU: {properties.name}; VRAM: {properties.total_memory / 1024**3:.1f} GiB")
                x = torch.randn(32, 32, device="cuda", requires_grad=True)
                (x @ x).square().mean().backward()
                torch.cuda.synchronize()
                report(True, "CUDA tensor forward/backward")
            except Exception as exc:
                report(False, f"CUDA computation failed: {exc}")
    if "torchvision" in modules and torch is not None:
        try:
            # Detect a torch / torchvision binary mismatch, not just a successful import.
            modules["torchvision"].ops.nms(torch.tensor([[0., 0., 2., 2.]]), torch.tensor([1.]), 0.5)
            from torch.utils.tensorboard import SummaryWriter
            report(True, "torchvision native ops and PyTorch TensorBoard integration")
        except Exception as exc:
            report(False, f"Package compatibility: {exc}")
    for tool in ("git", "curl"):
        print(f"[{'OK' if shutil.which(tool) else 'WARN'}] {tool}: {shutil.which(tool) or 'not installed'}")
    data_root = args.data_root.resolve()
    disk_path = data_root
    while not disk_path.exists():
        disk_path = disk_path.parent
    print(f"Data root: {data_root}; free disk: {shutil.disk_usage(disk_path).free / 1024**3:.1f} GiB")
    if not args.env_only:
        for name in ("net.py", "function.py", "input/content/cornell.jpg", "input/style/woman_with_hat_matisse.jpg"):
            report((REPO / name).is_file(), f"Upstream asset: {name}")
        if (REPO / ".git").exists() and shutil.which("git"):
            report(revision() == REVISION, "Pinned upstream revision")
            changes = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], text=True)
            report(not changes.strip(), "Upstream tracked files unchanged")
        report(VGG.is_file() and VGG.stat().st_size == 80102481, f"VGG weight file: {VGG}")
        if torch is not None and VGG.is_file() and (REPO / "net.py").is_file():
            try:
                sys.path.insert(0, str(REPO))
                import net
                net.vgg.load_state_dict(torch.load(VGG, map_location="cpu", weights_only=True))
                report(True, "VGG weights load with exact matching keys and shapes")
            except Exception as exc:
                report(False, f"VGG load failed: {exc}")
        for folder in (data_root / "train2014", data_root / "wikiart"):
            paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            report(len(paths) >= 4, f"{folder}: {len(paths)} images")
            if paths and "PIL" in modules:
                try:
                    from PIL import Image
                    selected = paths if args.full_images else paths[:20]
                    for path in selected:
                        with Image.open(path) as image:
                            image.convert("RGB").load()
                    report(True, f"Decoded {len(selected)} images from {folder.name}")
                except Exception as exc:
                    report(False, f"Unreadable image {path}: {exc}")
    print(f"\n{'PASS' if not failures else 'FAIL'}: {len(failures)} blocking issue(s). No training started.")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup-code", help="Clone pinned upstream code without overwriting existing files")
    checker = sub.add_parser("check", help="Check dependencies, CUDA, code, weights and datasets")
    checker.add_argument("--env-only", action="store_true")
    checker.add_argument("--full-images", action="store_true", help="Decode all dataset images instead of a sample")
    checker.add_argument("--data-root", type=Path, default=ROOT / "data/adain")
    downloader = sub.add_parser("download", help="Download vgg, coco or wikiart; never starts training")
    downloader.add_argument("asset", choices=("vgg", "coco", "wikiart"))
    downloader.add_argument("--data-root", type=Path, default=ROOT / "data/adain")
    downloader.add_argument("--archive", type=Path, help="Existing WikiArt ZIP; avoids Kaggle authentication")
    args = parser.parse_args()
    try:
        if args.command == "check":
            return check(args)
        if args.command == "setup-code":
            setup_code()
        else:
            download(args)
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
