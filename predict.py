import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.datasets import OxfordIIITPet

from evaluate import load_checkpoint
from transform import build_transforms


@torch.inference_mode()
def predict_image(model, image, eval_tf, class_names, device, topk=5):
    tensor = eval_tf(image.convert("RGB")).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]
    scores, indices = probs.topk(min(topk, len(class_names)))
    return [(class_names[i], s.item()) for s, i in zip(scores, indices)]


def main():
    parser = argparse.ArgumentParser(description="Identify pet breeds using a trained checkpoint.")
    parser.add_argument("images", nargs="*", type=Path, help="Path(s) to pet image files.")
    parser.add_argument("--checkpoint", type=Path, default=Path("best_model.pt"))
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--samples", type=int, default=0, help="Run predictions on N test-set samples.")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if not args.images and args.samples <= 0:
        parser.error("Provide image path(s) or --samples N")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(args.checkpoint, device)
    model.eval()
    preprocess = meta["preprocess"]
    _, eval_tf = build_transforms(
        image_size=preprocess["image_size"],
        resize_size=preprocess["resize_size"],
        mean=preprocess["mean"],
        std=preprocess["std"],
        interpolation=preprocess.get("interpolation", "bicubic"),
    )
    class_names = meta["class_names"]
    if class_names is None:
        class_names = OxfordIIITPet(root="./data", split="test", target_types="category", download=False).classes

    for path in args.images:
        with Image.open(path) as img:
            preds = predict_image(model, img, eval_tf, class_names, device, topk=args.topk)
        print(f"\n{path}:")
        for breed, prob in preds:
            print(f"  {breed:<28s} {prob:.1%}")

    if args.samples > 0:
        dataset = OxfordIIITPet(root="./data", split="test", target_types="category", download=False)
        step = max(1, len(dataset) // args.samples)
        indices = list(range(0, len(dataset), step))[: args.samples]
        print(f"\nSample predictions from test set ({len(indices)} images):")
        for idx in indices:
            img, label = dataset[idx]
            preds = predict_image(model, img, eval_tf, class_names, device, topk=3)
            top_breed, top_prob = preds[0]
            status = "OK" if top_breed == class_names[label] else "WRONG"
            print(f"  [#{idx:4d}] True: {class_names[label]:<26s} | Pred: {top_breed:<26s} ({top_prob:.1%}) [{status}]")


if __name__ == "__main__":
    main()
