import argparse
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from model import build_model, get_preprocess_config
from split import build_loaders
from transform import build_transforms


@torch.inference_mode()
def evaluate_loader(model, loader, device, loss_fn=None, amp_dtype=None, tta=False, collect_errors=False):
    model.eval()
    criterion = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()
    total = 0
    total_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    confused = Counter()
    per_class_total = Counter()
    per_class_correct = Counter()

    use_amp = device.type == "cuda" and amp_dtype is not None
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(images)
            if tta:
                flipped = torch.flip(images, dims=[3])
                logits = 0.5 * (logits + model(flipped))
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total += batch_size
        total_loss += loss.item() * batch_size

        top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
        preds = top5[:, 0]
        top1_correct += (preds == labels).sum().item()
        top5_correct += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()

        if collect_errors:
            for t, p in zip(labels.tolist(), preds.tolist()):
                per_class_total[t] += 1
                if t == p:
                    per_class_correct[t] += 1
                else:
                    confused[(t, p)] += 1

    metrics = {
        "loss": total_loss / total,
        "top1": top1_correct / total,
        "top5": top5_correct / total,
        "correct": top1_correct,
        "total": total,
    }
    if collect_errors:
        metrics["confused"] = confused
        metrics["per_class_total"] = per_class_total
        metrics["per_class_correct"] = per_class_correct
    return metrics


def load_checkpoint(checkpoint_path, device, arch_override=None):
    raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        arch = raw["arch"]
        num_classes = raw.get("num_classes", 37)
        preprocess = raw.get("preprocess") or get_preprocess_config(arch)
        class_names = raw.get("class_names")
        model = build_model(arch=arch, num_classes=num_classes, pretrained=False, dropout=0.0)
        model.load_state_dict(raw["model_state_dict"])
        meta = {
            "arch": arch,
            "epoch": raw.get("epoch"),
            "val_accuracy": raw.get("val_accuracy"),
            "class_names": class_names,
            "preprocess": preprocess,
        }
        return model.to(device), meta

    arch = arch_override or "baseline"
    preprocess = get_preprocess_config(arch)
    model = build_model(arch=arch, num_classes=37, pretrained=False, dropout=0.0)
    model.load_state_dict(raw)
    meta = {
        "arch": arch,
        "epoch": None,
        "val_accuracy": None,
        "class_names": None,
        "preprocess": preprocess,
    }
    return model.to(device), meta


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained pet breed classifier.")
    parser.add_argument("--checkpoint", type=Path, default=Path("best_model.pt"))
    parser.add_argument("--arch", type=str, default=None, help="Architecture hint for raw state_dict files (e.g. cnn.pt).")
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--tta", action="store_true", help="Average predictions with horizontal flips.")
    parser.add_argument("--errors", action="store_true", help="Print top confusions and weakest breeds.")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model, meta = load_checkpoint(args.checkpoint, device, arch_override=args.arch)
    preprocess = meta["preprocess"]

    train_tf, eval_tf = build_transforms(
        image_size=preprocess["image_size"],
        resize_size=preprocess["resize_size"],
        mean=preprocess["mean"],
        std=preprocess["std"],
        interpolation=preprocess.get("interpolation", "bicubic"),
    )
    _, val_loader, test_loader, classes = build_loaders(
        train_transform=train_tf,
        eval_transform=eval_tf,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    tta_note = " + TTA" if args.tta else ""
    print(f"Checkpoint: {args.checkpoint} | arch={meta['arch']} | device={device}{tta_note}")
    if meta["epoch"] is not None:
        print(f"Saved at epoch {meta['epoch']} (val acc {meta['val_accuracy']:.2%})")

    splits = []
    if args.split in ("val", "both"):
        splits.append(("Validation", val_loader))
    if args.split in ("test", "both"):
        splits.append(("Test", test_loader))

    for name, loader in splits:
        metrics = evaluate_loader(
            model,
            loader,
            device,
            amp_dtype=amp_dtype,
            tta=args.tta,
            collect_errors=args.errors,
        )
        print(
            f"{name}: top-1 {metrics['top1']:.2%} ({metrics['correct']}/{metrics['total']}) | "
            f"top-5 {metrics['top5']:.2%} | loss {metrics['loss']:.4f}"
        )
        if args.errors:
            per_class_acc = [
                (metrics["per_class_correct"][i] / metrics["per_class_total"][i], i)
                for i in sorted(metrics["per_class_total"])
            ]
            per_class_acc.sort()
            print("  Weakest 5 breeds:")
            for acc, idx in per_class_acc[:5]:
                c = metrics["per_class_correct"][idx]
                t = metrics["per_class_total"][idx]
                print(f"    - {classes[idx]}: {acc:.1%} ({c}/{t})")
            print("  Most frequent confusions:")
            for (true_idx, pred_idx), count in metrics["confused"].most_common(5):
                print(f"    - {classes[true_idx]} -> {classes[pred_idx]}: {count}")


if __name__ == "__main__":
    main()
