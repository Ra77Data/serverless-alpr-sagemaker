"""
Script de inferencia para el endpoint de SageMaker (contenedor PyTorch inference).

Implementa el contrato estándar que SageMaker espera:
    model_fn, input_fn, predict_fn, output_fn

El modelo, el vocabulario y la decodificación se importan de `ocr_model.py`
(módulo compartido con entrenamiento). Este archivo se empaqueta junto al
modelo (model.pth) y al módulo compartido, y se despliega como SageMaker
Serverless Inference Endpoint (bajo demanda, costo ~0 en reposo, consistente
con el enfoque event-driven/serverless del resto del proyecto).
"""

import base64
import io
import json

import torch
from PIL import Image

from ocr_model import CRNN, TRANSFORM, decode_greedy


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
