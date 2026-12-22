import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn

from evaluate import validation_accuracy
from model import PetCNN


def save_weights(model, checkpoint):
    with NamedTemporaryFile(dir=checkpoint.parent, suffix=".tmp", delete=False) as file:
        pending = Path(file.name)
    try:
        torch.save(model.state_dict(), pending)
        pending.replace(checkpoint)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Train a CNN to classify pet breeds.")
    parser.add_argument("--epochs", type=int, default=1, help="number of training passes")
    parser.add_argument("--resume", action="store_true", help="continue from cnn.pt")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    checkpoint = Path("cnn.pt")
    if args.resume and not checkpoint.is_file():
        parser.error("--resume requires cnn.pt in the project folder")

    from split import train_loader, val_loader
    from training_plot import TrainingPlot

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PetCNN().to(device)
    if args.resume:
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(weights)
        print(f"Loaded {checkpoint} for {args.epochs} additional epoch(s).", flush=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    progress_plot = TrainingPlot(args.epochs)
    print(f"Training on {device} with {len(train_loader)} batches per epoch.", flush=True)

    for epoch in range(1, args.epochs + 1):
        print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
        start = perf_counter()
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            progress_plot.refresh()
        training_time = perf_counter() - start

        mean_loss = total_loss / len(train_loader.dataset)
        accuracy = validation_accuracy(model, val_loader, device)
        save_weights(model, checkpoint)
        print(
            f"Epoch {epoch}/{args.epochs} | training loss {mean_loss:.4f} | "
            f"validation accuracy {accuracy:.1%} | training time {training_time:.1f}s",
            flush=True,
        )
        progress_plot.update(epoch, mean_loss, accuracy)

    print(f"Saved model weights to {checkpoint}")
    progress_plot.save("training-progress.png")
    print("Saved training chart to training-progress.png")


if __name__ == "__main__":
    main()
