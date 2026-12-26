from torchvision.datasets import OxfordIIITPet


def build_datasets(train_transform, eval_transform, root="./data", download=False):
    trainval_aug = OxfordIIITPet(
        root=root,
        split="trainval",
        target_types="category",
        transform=train_transform,
        download=download,
    )
    trainval_eval = OxfordIIITPet(
        root=root,
        split="trainval",
        target_types="category",
        transform=eval_transform,
        download=download,
    )
    test_data = OxfordIIITPet(
        root=root,
        split="test",
        target_types="category",
        transform=eval_transform,
        download=download,
    )
    return trainval_aug, trainval_eval, test_data
