import argparse
from time import perf_counter

import torch
from torch import nn

from evaluate import validation_accuracy
from model import PetCNN


def main():
    parser = argparse.ArgumentParser(description="Train a CNN to classify pet breeds.")
    parser.add_argument("--epochs", type=int, default=1, help="number of training passes")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    from split import train_loader, val_loader
    from training_plot import TrainingPlot

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PetCNN().to(device)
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
        print(
            f"Epoch {epoch}/{args.epochs} | training loss {mean_loss:.4f} | "
            f"validation accuracy {accuracy:.1%} | training time {training_time:.1f}s",
            flush=True,
        )
        progress_plot.update(epoch, mean_loss, accuracy)

    torch.save(model.state_dict(), "cnn.pt")
    print("Saved model weights to cnn.pt")
    progress_plot.save("training-progress.png")
    print("Saved training chart to training-progress.png")


if __name__ == "__main__":
    main()
