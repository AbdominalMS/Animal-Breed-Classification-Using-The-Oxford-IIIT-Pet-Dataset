import torch
from torch.utils.data import DataLoader, Subset
from dataset import trainvalAug, trainvalEval, test_data

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(trainvalAug), generator=generator
).tolist()

split = int(0.8 * len(indices))

train_indices = indices[:split]
val_indices = indices[split:]

train_dataset = Subset(trainvalAug, train_indices)
val_dataset = Subset(trainvalEval, val_indices)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_data, batch_size=batch_size)

if __name__ == "__main__":
    for name, loader in (
        ("Train", train_loader),
        ("Validation", val_loader),
        ("Test", test_loader),
    ):
        images, labels = next(iter(loader))
        assert images.shape == (batch_size, 3, 224, 224), f"{name}: unexpected image shape"
        assert labels.shape == (batch_size,), f"{name}: unexpected label shape"
        assert labels.dtype == torch.long, f"{name}: expected integer labels"
        assert ((labels >= 0) & (labels < 37)).all(), f"{name}: breed label out of range"
        print(f"{name}: {len(loader.dataset)} images, batch {tuple(images.shape)}")
