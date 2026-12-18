from torchvision.datasets import OxfordIIITPet
from transform import trainTransform, testTransform
import matplotlib.pyplot as plt


trainvalAug = OxfordIIITPet(
    root = './data',
    split = "trainval",
    target_types = "category",
    transform=trainTransform,
    download = False
)

trainvalEval = OxfordIIITPet(
    root='./data',
    split= "trainval",
    target_types="category",
    transform=testTransform,
    download=False
)

test_data = OxfordIIITPet(
    root = './data',
    split = "test",
    target_types = "category",
    transform=testTransform,
    download = False
    )

