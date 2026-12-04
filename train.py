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

    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    set_seed(args.seed)

    # Build model, datasets and loaders.
    model = GFANet(
        num_classes=num_classes,
        reduction=model_cfg.get("reduction", 16),
    ).to(device)

    train_dataset = build_dataset(
        data_cfg["name"], data_root, split="train", ignore_index=ignore_index
    )
    val_dataset = build_dataset(
        data_cfg["name"], data_root, split="val", ignore_index=ignore_index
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
    scheduler = torch.optim.lr_scheduler.PolyLR(
        optimizer, max_iters=epochs * len(train_loader), power=0.9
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
    best_miou = 0.0

    for epoch in range(epochs):
        model.train()
        loss_meter = AverageMeter()
        start = time.time()

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images, labels = images.to(device), labels.to(device)

            if uat is not None:
                loss = uat.training_step(images, labels, optimizer)
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            scheduler.step()
            loss_meter.update(loss, images.size(0))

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
            "miou": miou,
        }
        save_checkpoint(ckpt, os.path.join(args.save_dir, "last.pth"))
        if miou > best_miou:
            best_miou = miou
            save_checkpoint(ckpt, os.path.join(args.save_dir, "best.pth"))

    print(f"训练完成，最佳 mIoU: {best_miou:.2f}%")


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
