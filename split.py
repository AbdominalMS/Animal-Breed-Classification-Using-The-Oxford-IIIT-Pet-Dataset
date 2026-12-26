import torch
from torch.utils.data import DataLoader, Subset

from dataset import build_datasets
from transform import testTransform, trainTransform


def build_loaders(
    train_transform=trainTransform,
    eval_transform=testTransform,
    batch_size=32,
    num_workers=0,
    pin_memory=False,
    seed=42,
    root="./data",
):
    trainval_aug, trainval_eval, test_data = build_datasets(
        train_transform=train_transform,
        eval_transform=eval_transform,
        root=root,
        download=False,
    )

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(trainval_aug), generator=generator).tolist()
    split_idx = int(0.8 * len(indices))

    train_dataset = Subset(trainval_aug, indices[:split_idx])
    val_dataset = Subset(trainval_eval, indices[split_idx:])

    persistent = num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    return train_loader, val_loader, test_loader, trainval_eval.classes


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = build_loaders()
    print(f"Classes: {len(classes)}")
    for name, loader in (
        ("Train", train_loader),
        ("Validation", val_loader),
        ("Test", test_loader),
    ):
        images, labels = next(iter(loader))
        assert images.shape[1:] == (3, 224, 224), f"{name}: unexpected image shape"
        assert labels.dtype == torch.long, f"{name}: expected integer labels"
        assert ((labels >= 0) & (labels < len(classes))).all(), f"{name}: label out of range"
        print(f"{name}: {len(loader.dataset)} images, batch {tuple(images.shape)}")
