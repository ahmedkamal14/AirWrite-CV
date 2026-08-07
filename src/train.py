"""
Executable training script for EMNIST SimpleCharCNN model.
Trains PyTorch model on GPU, evaluates accuracy, and exports model to ONNX format.
"""

import argparse
from pathlib import Path
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import onnx
import onnxruntime as ort

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import MODEL_CONFIG
from src.dataset import EMNISTDataModule
from src.model import SimpleCharCNN


def parse_args() -> argparse.Namespace:
    """Parse CLI training arguments."""
    parser = argparse.ArgumentParser(
        description="AirWrite CV - EMNIST CNN Training & ONNX Export Pipeline"
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (default: 0.001)")
    parser.add_argument("--data-dir", type=str, default="data", help="Root data cache path (default: data)")
    return parser.parse_args()


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train model for 1 epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on validation/test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def export_to_onnx(
    model: nn.Module,
    onnx_path: str,
    device: torch.device,
) -> None:
    """Export trained PyTorch model to ONNX format and verify inference."""
    model.eval()
    dummy_input = torch.randn(1, 1, 28, 28, device=device)

    print(f"\n[ONNX EXPORT] Exporting model to '{onnx_path}'...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    # Verify ONNX model structure
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(" [ONNX VERIFY] Model structure verified cleanly!")

    # Verify with ONNX Runtime session
    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {"input": dummy_input.cpu().numpy()}
    ort_outs = ort_session.run(None, ort_inputs)
    print(f" [ONNX RUNTIME] Session test successful! Output shape: {ort_outs[0].shape}")


def main() -> None:
    """Main training & export loop."""
    args = parse_args()

    # Create output directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print(" AirWrite CV - Sprint 6: EMNIST Machine Learning Pipeline")
    print(f" Target Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print("=" * 65)

    # Load data loaders
    print("\n[DATASET] Loading EMNIST Balanced dataset...")
    data_module = EMNISTDataModule(root_dir=args.data_dir, batch_size=args.batch_size)
    train_loader, val_loader, test_loader = data_module.get_data_loaders()

    print(f" Dataset Split: Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | Test={len(test_loader.dataset)}")

    # Instantiate model, optimizer, loss
    model = SimpleCharCNN(num_classes=MODEL_CONFIG["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_acc = 0.0
    pth_path = MODEL_CONFIG["pth_model_path"]
    onnx_path = MODEL_CONFIG["onnx_model_path"]

    start_time = time.time()

    print("\n[TRAINING] Starting training pipeline...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)
        t_elapsed = time.time() - t0

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            torch.save(model.state_dict(), pth_path)

        print(
            f" Epoch [{epoch:02d}/{args.epochs:02d}] ({t_elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}% "
            f"{'⭐ [BEST]' if is_best else ''}"
        )

    total_time = time.time() - start_time
    print(f"\n[TRAINING COMPLETE] Finished {args.epochs} epochs in {total_time:.1f} seconds.")

    # Evaluate on held-out test split using best model weights
    model.load_state_dict(torch.load(pth_path, weights_only=True))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"[TEST EVALUATION] Best Model Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}%")

    # Export to ONNX
    export_to_onnx(model, onnx_path, device)
    print("\n[SUCCESS] Sprint 6 EMNIST Pipeline execution complete!")


if __name__ == "__main__":
    main()
