"""
Emergency Vehicle Detection Model Training
============================================
Trains a ResNet18-based CNN for binary classification:
  - emergency (ambulance, fire truck, police car)
  - non_emergency (regular vehicles)

Uses transfer learning with data augmentation for robust detection.

Datasets:
  - Kaggle: mahmoudshaheen1134/ambulance-dataset
  - Kaggle: abhisheksinghblr/emergency-vehicles-identification

Usage:
    python training/train_emergency_model.py [--epochs 30] [--batch-size 32]
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Train Emergency Vehicle Classifier")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0005, help="Learning rate (lower for full fine-tuning)")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Dataset directory (default: datasets/emergency_vehicle_dataset/merged)")
    parser.add_argument("--device", type=str, default="", help="Device: '' for auto, 'cpu', 'cuda'")
    return parser.parse_args()


def get_device(device_str: str):
    """Determine the best available device."""
    import torch
    if device_str:
        return torch.device(device_str)
    if torch.cuda.is_available():
        print("🎮 Using CUDA GPU")
        return torch.device("cuda")
    else:
        print("💻 Using CPU (training will be slower)")
        return torch.device("cpu")


def create_data_loaders(data_dir: Path, img_size: int, batch_size: int):
    """Create train and validation data loaders with augmentation."""
    import torch
    from torchvision import datasets, transforms

    # Training transforms with aggressive augmentation for better generalization
    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.05),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2),
    ])

    # Validation transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load datasets
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists():
        print(f"❌ Training data not found at: {train_dir}")
        print(f"   Run: python datasets/download_datasets.py first")
        sys.exit(1)

    train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=val_transform)

    print(f"\n📊 Dataset Summary:")
    print(f"   Classes: {train_dataset.classes}")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True
    )

    return train_loader, val_loader, train_dataset.classes


def create_model(num_classes: int, device):
    """Create ResNet18-based transfer learning model."""
    import torch
    import torch.nn as nn
    from torchvision import models

    print(f"\n🏗️  Building ResNet18 Emergency Vehicle Classifier (Full Fine-Tuning)")

    # Load pretrained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # ALL layers are trainable (full fine-tuning for better accuracy)
    # This lets the model learn emergency-specific visual features
    # like siren lights, ambulance markings, and color patterns

    # Replace the final classification layer with a stronger head
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes)
    )

    model = model.to(device)
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    return model


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    import torch
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    import torch
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc, all_preds, all_labels


def save_model(model, classes, output_dir: Path, metrics: dict):
    """Save model and training metadata."""
    import torch
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save model weights
    model_path = output_dir / "emergency_classifier.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "architecture": "resnet18",
        "input_size": 224,
        "num_classes": len(classes),
    }, model_path)

    # Save config
    config = {
        "model_path": "models/emergency_detection/emergency_classifier.pth",
        "architecture": "resnet18",
        "classes": classes,
        "input_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
        "confidence_threshold": 0.7,
        "metrics": metrics,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n✅ Model saved to: {model_path}")
    print(f"   Config saved to: {output_dir / 'config.json'}")


def plot_training_history(history: dict, output_dir: Path):
    """Plot and save training curves."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss plot
        axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
        axes[0].plot(history["val_loss"], label="Val Loss", linewidth=2)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Emergency Vehicle Classifier - Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy plot
        axes[1].plot(history["train_acc"], label="Train Acc", linewidth=2)
        axes[1].plot(history["val_acc"], label="Val Acc", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_title("Emergency Vehicle Classifier - Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = output_dir / "training_curves.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"   Training curves: {plot_path}")
    except Exception as e:
        print(f"   ⚠️ Could not plot training curves: {e}")


def main():
    import torch
    import torch.nn as nn

    args = parse_args()

    print("🚑 Smart Traffic AI - Emergency Vehicle Model Training")
    print("=" * 60)

    # Setup
    device = get_device(args.device)
    data_dir = Path(args.data_dir) if args.data_dir else (
        PROJECT_ROOT / "datasets" / "emergency_vehicle_dataset" / "merged"
    )

    print(f"   Epochs: {args.epochs}")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Learning Rate: {args.lr}")
    print(f"   Image Size: {args.img_size}")
    print(f"   Data Dir: {data_dir}")
    print(f"   Device: {device}")

    # Create data loaders
    train_loader, val_loader, classes = create_data_loaders(
        data_dir, args.img_size, args.batch_size
    )

    # Create model
    model = create_model(len(classes), device)

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr, weight_decay=1e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    output_dir = PROJECT_ROOT / "models" / "emergency_detection"

    print(f"\n{'='*60}")
    print("🏋️ Starting Training...")
    print(f"{'='*60}\n")

    for epoch in range(args.epochs):
        start_time = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # Validate
        val_loss, val_acc, preds, labels = validate(model, val_loader, criterion, device)

        # Update scheduler
        scheduler.step()

        # Save history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch+1}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Time: {elapsed:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            metrics = {
                "best_epoch": epoch + 1,
                "best_val_acc": val_acc,
                "best_val_loss": val_loss,
                "train_acc": train_acc,
                "train_loss": train_loss,
            }
            save_model(model, classes, output_dir, metrics)
            print(f"   💾 New best model saved! (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n⏹️ Early stopping at epoch {epoch+1} (no improvement for {args.patience} epochs)")
                break

    # Plot training history
    plot_training_history(history, output_dir)

    # Final summary
    print(f"\n{'='*60}")
    print("🎉 Emergency Vehicle Classifier Training Complete!")
    print(f"{'='*60}")
    print(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"   Model saved to: {output_dir}")
    print(f"\n   To use in detection:")
    print(f"   from detection.ambulance_detector import AmbulanceDetector")
    print(f"   detector = AmbulanceDetector()")
    print(f"   is_emergency, confidence = detector.is_emergency(image)")


if __name__ == "__main__":
    main()
