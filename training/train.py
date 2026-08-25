"""
Entrenamiento de un modelo CRNN (CNN + BiLSTM + CTC) para OCR de patentes.

Diseñado para correr como SageMaker Training Job en modo script (PyTorch estimator).
Lee los datos desde el canal 'train' (SM_CHANNEL_TRAIN) y guarda el modelo
entrenado en SM_MODEL_DIR para que SageMaker lo suba a S3 automáticamente.

El modelo, el vocabulario y la decodificación viven en `ocr_model.py`
(módulo compartido con inferencia) para evitar divergencias entre ambos.

Ejemplo de invocación local (debug):
    python train.py --epochs 2 --data-dir ./dataset --model-dir ./model_out

Ejemplo de invocación real vía SageMaker Estimator (ver README.md del proyecto).
"""

import argparse
import csv
import os

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from ocr_model import CRNN, VOCAB, CHAR2IDX, IDX2CHAR, TRANSFORM, decode_greedy


class PlateDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.images_dir = os.path.join(data_dir, "images")
        self.samples = []
        with open(os.path.join(data_dir, "labels.csv")) as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append((row["filename"], row["label"]))
        self.transform = transform or TRANSFORM

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        img = Image.open(os.path.join(self.images_dir, filename)).convert("RGB")
        img = self.transform(img)
        target = torch.tensor([CHAR2IDX[c] for c in label], dtype=torch.long)
        return img, target, len(target)


def collate_fn(batch):
    imgs, targets, lengths = zip(*batch)
    imgs = torch.stack(imgs, 0)
    targets_cat = torch.cat(targets)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return imgs, targets_cat, lengths


def evaluate(model, val_loader, device):
    """Exact-match accuracy sobre el set de validación."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, targets, target_lengths in val_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            preds = decode_greedy(logits)
            offset = 0
            for i, length in enumerate(target_lengths.tolist()):
                true_label = "".join(
                    IDX2CHAR[idx] for idx in targets[offset: offset + length].tolist()
                )
                offset += length
                total += 1
                if preds[i] == true_label:
                    correct += 1
    return correct / max(1, total)


def save_checkpoint(model, model_dir, filename, best_acc):
    os.makedirs(model_dir, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "vocab": VOCAB, "best_val_acc": best_acc},
        os.path.join(model_dir, filename),
    )


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PlateDataset(args.data_dir)
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = CRNN(num_classes=len(VOCAB)).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for imgs, targets, target_lengths in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()

            logits = model(imgs)  # (T, B, C)
            log_probs = logits.log_softmax(2)
            input_lengths = torch.full(
                size=(imgs.size(0),), fill_value=logits.size(0), dtype=torch.long
            )

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {avg_loss:.4f} - val_exact_acc: {acc:.4f}")

        # Guarda el mejor modelo según val_exact_acc (checkpoint por época si mejora)
        if acc > best_acc:
            best_acc = acc
            epochs_without_improvement = 0
            save_checkpoint(model, args.model_dir, "model.pth", best_acc)
            print(f"  → Nuevo mejor modelo guardado (val_exact_acc={best_acc:.4f})")
        else:
            epochs_without_improvement += 1
            if args.early_stopping and epochs_without_improvement >= args.patience:
                print(f"Early stopping: sin mejora durante {args.patience} épocas.")
                break

    # Asegura que siempre exista un modelo final en model.pth
    final_path = os.path.join(args.model_dir, "model.pth")
    if not os.path.exists(final_path):
        save_checkpoint(model, args.model_dir, "model.pth", best_acc)

    print(f"Modelo guardado en {final_path} (mejor val_exact_acc={best_acc:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Hiperparámetros
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--early-stopping", action="store_true", help="Activa early stopping")
    parser.add_argument("--patience", type=int, default=5, help="Épocas sin mejora antes de parar")
    # Rutas SageMaker (con defaults locales para debug fuera de SageMaker)
    parser.add_argument("--data-dir", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "./dataset"))
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "./model_out"))
    args = parser.parse_args()

    train(args)
