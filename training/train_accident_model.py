"""
Accident Detection Model Training
===================================
Trains a ResNet18-based CNN for binary classification:
  - accident (collision, crash, vehicle damage)
  - non_accident (normal traffic)

Uses transfer learning with temporal-aware augmentation.

Dataset:
  - GitHub: mghatee/Accident-Images-Analysis-Dataset

Usage:
    python training/train_accident_model.py [--epochs 30] [--batch-size 32]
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
    parser = argparse.ArgumentParser(description="Train Accident Detection Classifier")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Dataset directory (default: datasets/accident_dataset/organized)")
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

    # Training transforms - aggressive augmentation for accident detection
    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.RandomGrayscale(p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2),
    ])

    # Validation transforms
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists() or not any(train_dir.iterdir()):
        print(f"❌ Training data not found or is empty at: {train_dir}")
        print(f"   Run: python datasets/download_datasets.py first")
        print(f"   (If on Colab, ensure the GitHub clone succeeded and organized files into train/val)")
        sys.exit(1)

    train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=val_transform)

    print(f"\n📊 Dataset Summary:")
    print(f"   Classes: {train_dataset.classes}")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")

    # Check class balance
    class_counts = {}
    for _, label in train_dataset.samples:
        cls = train_dataset.classes[label]
        class_counts[cls] = class_counts.get(cls, 0) + 1
    print(f"   Class distribution (train): {class_counts}")

    # Compute class weights for imbalanced datasets
    import torch
    total = sum(class_counts.values())
    weights = [total / (len(class_counts) * class_counts.get(c, 1)) for c in train_dataset.classes]
    sample_weights = [weights[label] for _, label in train_dataset.samples]
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, sampler=sampler,
        num_workers=2, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True
    )

    return train_loader, val_loader, train_dataset.classes, weights


def create_model(num_classes: int, device):
    """Create ResNet18-based accident detection model."""
    import torch
    import torch.nn as nn
    from torchvision import models

    print(f"\n🏗️  Building ResNet18 Accident Detection Classifier")

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze early layers
    for param in list(model.parameters())[:-20]:
        param.requires_grad = False

    # Custom classifier head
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

    for inputs, labels in train_loader:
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

    return running_loss / len(train_loader), 100.0 * correct / total


def validate(model, val_loader, criterion, device):
    """Validate the model with detailed metrics."""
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


def compute_classification_report(preds, labels, classes, output_dir: Path):
    """Compute and save detailed classification metrics."""
    try:
        from sklearn.metrics import classification_report, confusion_matrix

        report = classification_report(labels, preds, target_names=classes, output_dict=True)
        cm = confusion_matrix(labels, preds)

        print(f"\n📊 Classification Report:")
        print(classification_report(labels, preds, target_names=classes))

        # Save report
        with open(output_dir / "classification_report.json", "w") as f:
            json.dump(report, f, indent=2)

        # Plot confusion matrix
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=classes, yticklabels=classes, ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Accident Detection - Confusion Matrix")
            plt.tight_layout()
            plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
            plt.close()
        except Exception:
            pass

        return report
    except ImportError:
        print("⚠️ sklearn not available for classification report")
        return None


def save_model(model, classes, output_dir: Path, metrics: dict):
    """Save model and training metadata."""
    import torch
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "accident_classifier.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "architecture": "resnet18",
        "input_size": 224,
        "num_classes": len(classes),
    }, model_path)

    config = {
        "model_path": "models/accident_detection/accident_classifier.pth",
        "architecture": "resnet18",
        "classes": classes,
        "input_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
        "confidence_threshold": 0.75,
        "temporal_smoothing_frames": 5,
        "metrics": metrics,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n✅ Model saved to: {model_path}")


def plot_training_history(history: dict, output_dir: Path):
    """Plot training curves."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
        axes[0].plot(history["val_loss"], label="Val Loss", linewidth=2)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Accident Classifier - Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(history["train_acc"], label="Train Acc", linewidth=2)
        axes[1].plot(history["val_acc"], label="Val Acc", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_title("Accident Classifier - Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / "training_curves.png", dpi=150)
        plt.close()
        print(f"   Training curves saved: {output_dir / 'training_curves.png'}")
    except Exception as e:
        print(f"   ⚠️ Could not plot: {e}")


def main():
    import torch
    import torch.nn as nn

    args = parse_args()

    print("💥 Smart Traffic AI - Accident Detection Model Training")
    print("=" * 60)

    device = get_device(args.device)
    data_dir = Path(args.data_dir) if args.data_dir else (
        PROJECT_ROOT / "datasets" / "accident_dataset" / "organized"
    )

    print(f"   Epochs: {args.epochs}")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Learning Rate: {args.lr}")
    print(f"   Image Size: {args.img_size}")
    print(f"   Data Dir: {data_dir}")
    print(f"   Device: {device}")

    # Data loaders
    train_loader, val_loader, classes, class_weights = create_data_loaders(
        data_dir, args.img_size, args.batch_size
    )

    # Model
    model = create_model(len(classes), device)

    # Weighted loss for class imbalance
    weight_tensor = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    output_dir = PROJECT_ROOT / "models" / "accident_detection"

    print(f"\n{'='*60}")
    print("🏋️ Starting Training...")
    print(f"{'='*60}\n")

    for epoch in range(args.epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, preds, labels = validate(model, val_loader, criterion, device)
        scheduler.step()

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
            best_preds, best_labels = preds, labels
            print(f"   💾 New best model! (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n⏹️ Early stopping at epoch {epoch+1}")
                break

    # Classification report on best model
    if 'best_preds' in dir():
        compute_classification_report(best_preds, best_labels, classes, output_dir)

    # Plot history
    plot_training_history(history, output_dir)

    print(f"\n{'='*60}")
    print("🎉 Accident Detection Model Training Complete!")
    print(f"{'='*60}")
    print(f"   Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"   Model saved to: {output_dir}")
    print(f"\n   To use in detection:")
    print(f"   from detection.accident_detector import AccidentDetector")
    print(f"   detector = AccidentDetector()")
    print(f"   is_accident, confidence = detector.detect_accident(frame)")


if __name__ == "__main__":
    main()
