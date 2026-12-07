"""Training script for GFANet.

Supports both standard training and the universal adversarial training (UAT)
strategy introduced in the paper.

Usage:
    python train.py --config configs/uavid.yaml
    python train.py --config configs/uavid.yaml --adv_train --eps 0.04
"""

import argparse
import os
import time

import torch
from gpu_runtime import Precision, floats, require_device
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import GFANet, SegmentationLoss
from data import build_dataset
from defense import UniversalAdversarialTraining
from utils import SegMetrics, load_config, set_seed, save_checkpoint, AverageMeter

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(iterable, **kwargs):
        return iterable


def parse_args():
    parser = argparse.ArgumentParser(description="Train GFANet")
    parser.add_argument("--config", type=str, default="configs/uavid.yaml")
    parser.add_argument("--data-root", type=str, default=None,
                        help="override dataset root from config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--adv-train", action="store_true",
                        help="enable universal adversarial training")
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # Resolve hyperparameters (CLI overrides config).
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]

    epochs = args.epochs or train_cfg.get("epochs", 1000)
    batch_size = args.batch_size or train_cfg.get("batch_size", 8)
    lr = args.lr or train_cfg.get("lr", 0.001)
    eps = args.eps if args.eps is not None else cfg.get("attack", {}).get("eps", 0.04)
    num_classes = data_cfg["num_classes"]
    ignore_index = data_cfg.get("ignore_index", 255)
    data_root = args.data_root or data_cfg["root"]

    device = require_device(args.device)
    precision = Precision(device, args.precision)
    if args.adv_train and args.precision != "fp32":
        raise ValueError("Adversarial inner-loop training currently requires --precision fp32")
    set_seed(args.seed)

    # Build model, datasets and loaders.
    model = GFANet(
        num_classes=num_classes,
        reduction=model_cfg.get("reduction", 16),
    ).to(device)

    train_dataset = build_dataset(
        data_cfg["name"], data_root, split="train", ignore_index=ignore_index, crop_size=data_cfg.get("crop_size",512), eval_size=data_cfg.get("eval_size",512)
    )
    val_dataset = build_dataset(
        data_cfg["name"], data_root, split="val", ignore_index=ignore_index, eval_size=data_cfg.get("eval_size",512)
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    criterion = SegmentationLoss(ignore_index=ignore_index)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr,
        momentum=train_cfg.get("momentum", 0.9),
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.PolynomialLR(
        optimizer, total_iters=epochs * len(train_loader), power=0.9
    )

    uat = None
    if args.adv_train:
        uat = UniversalAdversarialTraining(
            model, eps=eps,
            alpha=cfg.get("attack", {}).get("alpha", 2 / 255),
            iterations=cfg.get("attack", {}).get("uat_iterations", 7),
            sigma=cfg.get("attack", {}).get("sigma", 0.05),
            ignore_index=ignore_index, device=device,
        )

    os.makedirs(args.save_dir, exist_ok=True)
    best_miou = -float("inf")
    start_epoch = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved.get("config", cfg) != cfg:
            raise ValueError("Resume requires the same data/model configuration")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        if "scheduler" in saved:scheduler.load_state_dict(saved["scheduler"])
        precision.restore(saved)
        start_epoch = saved["epoch"]
        best_miou = saved.get("best_miou", saved.get("miou", best_miou))
    for epoch in range(start_epoch, epochs):
        set_seed(args.seed + epoch)
        model.train()
        loss_meter = AverageMeter()
        start = time.time()

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images, labels = images.to(device), labels.to(device)

            if uat is not None:
                loss = uat.training_step(images, labels, optimizer)
            else:
                optimizer.zero_grad(set_to_none=True)
                with precision.autocast():
                    logits = model(images)
                loss = criterion(logits.float(), labels)
                precision.backward_step(loss, optimizer, model.parameters(), 5.)

            scheduler.step()
            loss_meter.update(float(loss.detach()) if torch.is_tensor(loss) else loss, images.size(0))

        # Validation.
        miou = evaluate(model, val_loader, device, num_classes, ignore_index)
        print(
            f"Epoch [{epoch+1:03d}/{epochs}] loss={loss_meter.avg:.4f} "
            f"mIoU={miou:.2f}% time={time.time()-start:.1f}s"
        )

        ckpt = {
            "epoch": epoch + 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "miou": miou, "best_miou": max(miou, best_miou), "config": cfg,
            "scheduler": scheduler.state_dict(), **precision.state(),
        }
        save_checkpoint(ckpt, os.path.join(args.save_dir, "last.pth"))
        if miou > best_miou:
            best_miou = miou
            save_checkpoint(ckpt, os.path.join(args.save_dir, "best.pth"))

    print(f"Training complete. Best validation mIoU: {best_miou:.2f}%")


@torch.no_grad()
def evaluate(model, loader, device, num_classes, ignore_index=255):
    """Quick validation returning mIoU."""
    model.eval()
    metric = SegMetrics(num_classes, ignore_index)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        metric.update(preds.cpu().numpy(), labels.cpu().numpy())
    return metric.compute()["mIoU"]


if __name__ == "__main__":
    main()
