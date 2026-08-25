"""
Definición compartida del modelo CRNN (CNN + BiLSTM + CTC) para OCR de patentes.

Este módulo es la fuente única de verdad del modelo, el vocabulario y la
decodificación CTC. Lo importan tanto `training/train.py` como
`inference/inference.py`, para evitar que ambos diverjan.
"""

import string

import torch
import torch.nn as nn
import torchvision.transforms as T

# Vocabulario: 26 letras (incluidas O e I) + 10 dígitos + blank de CTC (índice 0).
# Incluir O e I es intencional: el CRNN debe aprender a distinguirlas de 0 y 1,
# en lugar de excluirlas y depender de una heurística posterior que nunca podría
# recuperarlas si no están en el vocabulario de salida del modelo.
LETTERS = string.ascii_uppercase
DIGITS = string.digits
VOCAB = ["<blank>"] + list(LETTERS) + list(DIGITS)
CHAR2IDX = {c: i for i, c in enumerate(VOCAB)}
IDX2CHAR = {i: c for i, c in enumerate(VOCAB)}

# Transformación de entrada compartida por entrenamiento e inferencia.
# Es crítico que sea idéntica en ambos lados, o el modelo verá imágenes
# distintas a las que aprendió.
TRANSFORM = T.Compose(
    [
        T.Grayscale(num_output_channels=1),
        T.Resize((32, 128)),
        T.ToTensor(),
    ]
)


class CRNN(nn.Module):
    """CNN backbone + BiLSTM + salida CTC."""

    def __init__(self, num_classes, hidden_size=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),  # 32x16x64
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),  # 64x8x32
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),  # 128x4x32
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
        )
        self.rnn = nn.LSTM(
            input_size=128 * 4, hidden_size=hidden_size, num_layers=2,
            bidirectional=True, batch_first=True,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        features = self.cnn(x)  # (B, C, H, W)
        b, c, h, w = features.size()
        features = features.permute(0, 3, 1, 2).reshape(b, w, c * h)  # (B, W, C*H)
        rnn_out, _ = self.rnn(features)
        logits = self.fc(rnn_out)  # (B, W, num_classes)
        return logits.permute(1, 0, 2)  # (T, B, num_classes) para CTCLoss


def decode_greedy(logits):
    """Decodificación greedy + colapso CTC.

    Args:
        logits: tensor de forma (T, B, C) tal como lo devuelve CRNN.forward().
    Returns:
        Lista de strings, uno por elemento del batch.
    """
    preds = logits.argmax(2).permute(1, 0)  # (B, T)
    results = []
    for seq in preds:
        chars, prev = [], None
        for idx in seq.tolist():
            if idx != prev and idx != 0:
                chars.append(IDX2CHAR[idx])
            prev = idx
        results.append("".join(chars))
    return results
