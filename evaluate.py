from pathlib import Path

import torch

from model import PetCNN


@torch.inference_mode()
def validation_accuracy(model, val_loader, device):
    model.eval()
    correct = 0
    for images, labels in val_loader:
        predictions = model(images.to(device)).argmax(dim=1)
        correct += (predictions == labels.to(device)).sum().item()
    return correct / len(val_loader.dataset)


if __name__ == "__main__":
    checkpoint = Path("cnn.pt")
    if not checkpoint.is_file():
        raise SystemExit("Place the trained cnn.pt file in the project folder.")

    from split import val_loader

    device = torch.device("cpu")
    model = PetCNN()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    accuracy = validation_accuracy(model, val_loader, device)
    print(f"Validation accuracy: {accuracy:.1%}")
