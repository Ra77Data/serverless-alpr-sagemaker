"""
Script de inferencia para el endpoint de SageMaker (contenedor PyTorch inference).

Implementa el contrato estándar que SageMaker espera:
    model_fn, input_fn, predict_fn, output_fn

Este archivo se empaqueta junto al modelo (model.pth) y se despliega como
SageMaker Serverless Inference Endpoint (bajo demanda, costo ~0 en reposo,
consistente con el enfoque event-driven/serverless del resto del proyecto).
"""

import base64
import io
import json
import string

import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as T

LETTERS = string.ascii_uppercase.replace("O", "").replace("I", "")
DIGITS = string.digits
VOCAB = ["<blank>"] + list(LETTERS) + list(DIGITS)
IDX2CHAR = {i: c for i, c in enumerate(VOCAB)}

TRANSFORM = T.Compose(
    [
        T.Grayscale(num_output_channels=1),
        T.Resize((32, 128)),
        T.ToTensor(),
    ]
)


class CRNN(nn.Module):
    def __init__(self, num_classes, hidden_size=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
        )
        self.rnn = nn.LSTM(
            input_size=128 * 4, hidden_size=hidden_size, num_layers=2,
            bidirectional=True, batch_first=True,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        features = self.cnn(x)
        b, c, h, w = features.size()
        features = features.permute(0, 3, 1, 2).reshape(b, w, c * h)
        rnn_out, _ = self.rnn(features)
        logits = self.fc(rnn_out)
        return logits.permute(1, 0, 2)


def decode_greedy(logits):
    preds = logits.argmax(2).permute(1, 0)
    results = []
    for seq in preds:
        chars, prev = [], None
        for idx in seq.tolist():
            if idx != prev and idx != 0:
                chars.append(IDX2CHAR[idx])
            prev = idx
        results.append("".join(chars))
    return results


def model_fn(model_dir):
    """Carga el modelo una sola vez cuando el contenedor arranca."""
    checkpoint = torch.load(f"{model_dir}/model.pth", map_location="cpu")
    model = CRNN(num_classes=len(checkpoint["vocab"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def input_fn(request_body, content_type="application/json"):
    """Espera un JSON con la imagen recortada de la patente en base64 (PNG/JPG)."""
    if content_type != "application/json":
        raise ValueError(f"Content type no soportado: {content_type}")
    payload = json.loads(request_body)
    image_bytes = base64.b64decode(payload["image_base64"])
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0)  # (1, 1, 32, 128)
    return tensor


def predict_fn(input_tensor, model):
    with torch.no_grad():
        logits = model(input_tensor)
        preds = decode_greedy(logits)
    return preds[0]


def output_fn(prediction, accept="application/json"):
    return json.dumps({"plate_text": prediction}), accept
