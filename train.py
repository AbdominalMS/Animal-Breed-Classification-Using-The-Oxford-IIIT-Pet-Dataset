import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn

from evaluate import evaluate_loader
from model import (
    PRETRAINED_SPECS,
    build_model,
    get_preprocess_config,
    set_backbone_trainable,
    split_param_groups,
)


def atomic_save(payload, path):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def make_optimizer_and_scheduler(
    model,
    arch,
    backbone_lr,
    head_lr,
    weight_decay,
    stage_epochs,
    eta_min=1e-6,
):
    param_groups = split_param_groups(model, arch, backbone_lr, head_lr, weight_decay)
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, stage_epochs), eta_min=eta_min
    )
    return optimizer, scheduler


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained vision model on Oxford-IIIT Pet."
    )
    parser.add_argument(
        "--arch",
        default="convnext_small",
        choices=list(PRETRAINED_SPECS) + ["baseline"],
        help="Model architecture (default: convnext_small).",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Total number of epochs.")
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=2,
        help="Initial epochs with frozen backbone for head warmup.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--best-out", type=Path, default=Path("best_model.pt"))
    parser.add_argument("--last-out", type=Path, default=Path("last_checkpoint.pt"))
    parser.add_argument("--plot-out", type=Path, default=Path("training-progress.png"))
    parser.add_argument("--no-live-plot", action="store_true", help="Disable interactive chart window.")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pt.")
    parser.add_argument("--skip-test", action="store_true", help="Skip final test-set evaluation.")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.freeze_epochs < 0:
        parser.error("--freeze-epochs must be >= 0")
    if args.resume and not args.last_out.is_file():
        parser.error(f"--resume requires {args.last_out}")

    if args.no_live_plot:
        import matplotlib
        matplotlib.use("Agg")

    from split import build_loaders
    from training_plot import TrainingPlot
    from transform import build_transforms

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    preprocess = get_preprocess_config(args.arch)
    train_tf, eval_tf = build_transforms(
        image_size=preprocess["image_size"],
        resize_size=preprocess["resize_size"],
        mean=preprocess["mean"],
        std=preprocess["std"],
        interpolation=preprocess.get("interpolation", "bicubic"),
    )
    train_loader, val_loader, test_loader, class_names = build_loaders(
        train_transform=train_tf,
        eval_transform=eval_tf,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
    )

    is_baseline = args.arch == "baseline"
    freeze_epochs = 0 if is_baseline else min(args.freeze_epochs, args.epochs)

    print(
        f"Training {args.arch} on {device}"
        + (f" (AMP {amp_dtype})" if amp_dtype else "")
        + f" | img={preprocess['image_size']} | train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}",
        flush=True,
    )

    resume_state = None
    if args.resume:
        resume_state = torch.load(args.last_out, map_location=device, weights_only=False)
        args.arch = resume_state["arch"]
        model = build_model(
            arch=args.arch,
            num_classes=len(class_names),
            pretrained=False,
            dropout=args.dropout,
        ).to(device)
        model.load_state_dict(resume_state["model_state_dict"])
        start_epoch = resume_state["epoch"] + 1
        best_val_acc = resume_state["best_val_acc"]
        history = resume_state["history"]
        total_epochs = max(args.epochs, start_epoch)
        print(
            f"Resumed {args.arch} from {args.last_out} (epoch {start_epoch - 1}, best val {best_val_acc:.2%})",
            flush=True,
        )
    else:
        model = build_model(
            arch=args.arch,
            num_classes=len(class_names),
            pretrained=(not is_baseline),
            dropout=args.dropout,
        ).to(device)
        start_epoch = 1
        best_val_acc = -1.0
        history = {
            "epochs": [],
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_top5": [],
        }
        total_epochs = args.epochs

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters: {params_m:.2f}M", flush=True)

    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()

    title_prefix = f"{args.arch} transfer learning" if not is_baseline else "PetCNN baseline"
    progress_plot = TrainingPlot(
        total_epochs, title_prefix=title_prefix, show_live=(not args.no_live_plot)
    )
    if freeze_epochs > 0 and freeze_epochs < total_epochs:
        progress_plot.mark_unfreeze(freeze_epochs + 1)
    for e, tl, ta, vl, va in zip(
        history["epochs"],
        history["train_loss"],
        history["train_acc"],
        history["val_loss"],
        history["val_acc"],
    ):
        progress_plot.update(e, tl, ta, vl, va)

    # Configure optimizer/scheduler for the starting stage
    stage = None
    optimizer = None
    scheduler = None

    def configure_stage(epoch):
        nonlocal stage, optimizer, scheduler
        desired_stage = "frozen" if epoch <= freeze_epochs else "unfrozen"
        if desired_stage == stage:
            return
        stage = desired_stage
        if stage == "frozen":
            set_backbone_trainable(model, args.arch, False)
            optimizer, scheduler = make_optimizer_and_scheduler(
                model,
                args.arch,
                backbone_lr=0.0,
                head_lr=args.head_lr,
                weight_decay=args.weight_decay,
                stage_epochs=max(1, freeze_epochs),
                eta_min=args.head_lr * 0.2,
            )
            print(f"Stage 1 (head warmup): backbone frozen for epochs 1..{freeze_epochs}", flush=True)
        else:
            set_backbone_trainable(model, args.arch, True)
            unfrozen_epochs = max(1, total_epochs - freeze_epochs)
            optimizer, scheduler = make_optimizer_and_scheduler(
                model,
                args.arch,
                backbone_lr=args.backbone_lr,
                head_lr=(args.head_lr * 0.5 if not is_baseline else args.head_lr),
                weight_decay=args.weight_decay,
                stage_epochs=unfrozen_epochs,
                eta_min=1e-6,
            )
            print(
                f"Stage 2 (full fine-tune): unfroze backbone for epochs "
                f"{freeze_epochs + 1}..{total_epochs} (backbone_lr={args.backbone_lr}, "
                f"head_lr={args.head_lr * 0.5 if not is_baseline else args.head_lr})",
                flush=True,
            )

    if resume_state is not None:
        configure_stage(start_epoch)
        if resume_state.get("stage") == stage:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            scheduler.load_state_dict(resume_state["scheduler_state_dict"])

    for epoch in range(start_epoch, total_epochs + 1):
        configure_stage(epoch)
        start_time = perf_counter()
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)
            ):
                logits = model(images)
                loss = train_loss_fn(logits, labels)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_size = labels.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            progress_plot.refresh()

        scheduler.step()
        elapsed = perf_counter() - start_time

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples
        val_metrics = evaluate_loader(
            model, val_loader, device, loss_fn=eval_loss_fn, amp_dtype=amp_dtype
        )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["top1"]
        val_top5 = val_metrics["top5"]

        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_top5"].append(val_top5)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_payload = {
                "arch": args.arch,
                "num_classes": len(class_names),
                "class_names": class_names,
                "preprocess": preprocess,
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_acc,
                "val_top5": val_top5,
                "val_loss": val_loss,
                "history": history,
            }
            atomic_save(best_payload, args.best_out)

        last_payload = {
            "arch": args.arch,
            "stage": stage,
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
        }
        atomic_save(last_payload, args.last_out)

        marker = " *best*" if improved else ""
        print(
            f"Epoch {epoch:2d}/{total_epochs} [{stage}] | "
            f"train loss {train_loss:.4f} acc {train_acc:.1%} | "
            f"val loss {val_loss:.4f} top-1 {val_acc:.2%} top-5 {val_top5:.2%} | "
            f"{elapsed:.1f}s{marker}",
            flush=True,
        )
        progress_plot.update(epoch, train_loss, train_acc, val_loss, val_acc)
        progress_plot.save(args.plot_out)

    print(f"Saved best model to {args.best_out} (best val top-1 {best_val_acc:.2%})", flush=True)
    print(f"Saved training chart to {args.plot_out}", flush=True)

    if not args.skip_test and args.best_out.is_file():
        best_ckpt = torch.load(args.best_out, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_metrics = evaluate_loader(
            model, test_loader, device, loss_fn=eval_loss_fn, amp_dtype=amp_dtype
        )
        test_tta = evaluate_loader(
            model, test_loader, device, loss_fn=eval_loss_fn, amp_dtype=amp_dtype, tta=True
        )
        print(
            f"Best model on TEST (single-crop): top-1 {test_metrics['top1']:.2%} "
            f"({test_metrics['correct']}/{test_metrics['total']}) | "
            f"top-5 {test_metrics['top5']:.2%} | loss {test_metrics['loss']:.4f}",
            flush=True,
        )
        print(
            f"Best model on TEST (flip TTA):    top-1 {test_tta['top1']:.2%} "
            f"({test_tta['correct']}/{test_tta['total']}) | "
            f"top-5 {test_tta['top5']:.2%} | loss {test_tta['loss']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
