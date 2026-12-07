import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

def add_gaussian_noise(clean, noise_factor=0.4, generator=None):
    """先叠加 0.4 * N(0, 1)，再把像素裁剪到 [0, 1]。不修改原图。"""
    noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device,
                        generator=generator)
    return (clean + noise_factor * noise).clamp(0.0, 1.0)


def get_dataloaders(cfg):
    transform = transforms.Compose([transforms.ToTensor()])  # -> [0,1]
    train_ds = datasets.MNIST(cfg.data_dir, train=True,  download=True, transform=transform)
    test_ds  = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True,  num_workers=cfg.num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size,
                              shuffle=False, num_workers=cfg.num_workers)
    return train_loader, test_loader


def get_training_loaders(cfg, validation_size=5000):
    """从训练集划分验证集；测试集只用于最终对比。"""
    transform = transforms.ToTensor()
    dataset = datasets.MNIST(cfg.data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=transform)
    train_ds, val_ds = random_split(
        dataset, [len(dataset) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    options = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                   pin_memory=cfg.device.startswith("cuda"),
                   persistent_workers=cfg.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True,
                              generator=torch.Generator().manual_seed(cfg.seed), **options)
    val_loader = DataLoader(val_ds, shuffle=False, **options)
    test_loader = DataLoader(test_ds, shuffle=False, **options)
    return train_loader, val_loader, test_loader
