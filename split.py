import torch
from torch.utils.data import Subset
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

print(len(train_dataset))
print(len(val_dataset))
print(len(test_data))