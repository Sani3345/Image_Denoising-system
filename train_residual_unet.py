"""Train the report-aligned Residual U-Net on paired noisy/clean images."""
import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from skimage.metrics import structural_similarity

from dnd_dataset import DNDPairedDataset, find_pairs
from losses import CombinedCharbonnierSSIMLoss
from residual_unet import ResidualUNet


def batch_metrics(pred, target):
    mse = torch.mean((pred - target) ** 2).item()
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
    p = pred.detach().cpu().permute(0, 2, 3, 1).numpy()
    t = target.detach().cpu().permute(0, 2, 3, 1).numpy()
    ssim = np.mean([structural_similarity(t[i], p[i], channel_axis=2, data_range=1.0) for i in range(len(p))])
    return mse, float(psnr), float(ssim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Folder containing noisy/ and clean/ paired images")
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=192)
    parser.add_argument("--patches-per-image", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print("Device:", device)

    pairs = find_pairs(args.data)
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    val_count = max(1, round(len(pairs) * 0.1))
    val_pairs, train_pairs = pairs[:val_count], pairs[val_count:]
    if not train_pairs:
        raise ValueError("At least two paired images are required for a train/validation split.")

    train_ds = DNDPairedDataset(train_pairs, args.patch_size, True, args.patches_per_image)
    val_ds = DNDPairedDataset(val_pairs, args.patch_size, False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = ResidualUNet(base_channels=args.base_channels).to(device)
    criterion = CombinedCharbonnierSSIMLoss(alpha=0.8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    best_psnr = float("-inf")
    log_path = out / "training_history.csv"

    with log_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_mse", "val_psnr", "val_ssim", "learning_rate"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_total = 0.0
            for noisy, clean in train_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                optimizer.zero_grad(set_to_none=True)
                output = model(noisy)
                loss = criterion(output, clean)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_total += loss.item()
            train_loss = train_total / max(1, len(train_loader))

            model.eval()
            val_losses, mses, psnrs, ssims = [], [], [], []
            with torch.no_grad():
                for noisy, clean in val_loader:
                    noisy, clean = noisy.to(device), clean.to(device)
                    output = model(noisy)
                    val_losses.append(criterion(output, clean).item())
                    mse, psnr, ssim = batch_metrics(output, clean)
                    mses.append(mse); psnrs.append(psnr); ssims.append(ssim)
            val_loss = float(np.mean(val_losses))
            val_psnr = float(np.mean(psnrs))
            scheduler.step()
            lr_now = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, train_loss, val_loss, np.mean(mses), val_psnr, np.mean(ssims), lr_now])
            f.flush()
            print(f"Epoch {epoch:03d}/{args.epochs} | train {train_loss:.5f} | val {val_loss:.5f} | PSNR {val_psnr:.3f} dB | SSIM {np.mean(ssims):.4f}")

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "base_channels": args.base_channels,
                    "epoch": epoch,
                    "best_val_psnr": best_psnr,
                    "config": vars(args),
                }, out / "best_residual_unet.pth")
                print("Saved best checkpoint (highest validation PSNR).")

    print(f"Training complete. Best validation PSNR: {best_psnr:.3f} dB")
    print(f"Checkpoint: {out / 'best_residual_unet.pth'}")
    print(f"History: {log_path}")


if __name__ == "__main__":
    main()
