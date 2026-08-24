"""
Lambda handler actualizado del sistema ALPR.

Flujo:
  1. Trigger por evento S3 (nueva imagen subida).
  2. Rekognition detecta la región de la patente en la imagen (DetectText,
     usado aquí solo para obtener el bounding box, no el texto).
  3. Se recorta la región detectada.
  4. Se invoca el endpoint de SageMaker (modelo CRNN propio) para leer
     los caracteres de la patente.
  5. Se aplica la heurística de consolidación existente para limpiar
     ambigüedades (0/O, 1/I, etc.) según el formato de patente esperado.
  6. Resultado final se guarda en DynamoDB.

Variables de entorno esperadas:
  SAGEMAKER_ENDPOINT_NAME
  DYNAMODB_TABLE_NAME
"""

import base64
import io
import json
import os
import re

import boto3
from PIL import Image

s3 = boto3.client("s3")
rekognition = boto3.client("rekognition")
sagemaker_runtime = boto3.client("sagemaker-runtime")
dynamodb = boto3.resource("dynamodb")

SAGEMAKER_ENDPOINT_NAME = os.environ["SAGEMAKER_ENDPOINT_NAME"]
DYNAMODB_TABLE_NAME = os.environ["DYNAMODB_TABLE_NAME"]

# Formatos válidos de patente argentina, usados en la heurística de limpieza
PLATE_REGEX_OLD = re.compile(r"^[A-Z]{3}[0-9]{3}$")
PLATE_REGEX_MERCOSUR = re.compile(r"^[A-Z]{2}[0-9]{3}[A-Z]{1}$")


def detect_plate_region(bucket, key):
    """Usa Rekognition para encontrar el bounding box de la región con texto
    (la patente). Devuelve el bounding box normalizado (0-1) más probable."""
    response = rekognition.detect_text(
        Image={"S3Object": {"Bucket": bucket, "Name": key}}
    )
    candidates = [
        d for d in response["TextDetections"]
        if d["Type"] == "LINE" and d["Confidence"] > 70
    ]
    if not candidates:
        return None
    # Heurística simple: nos quedamos con la detección de mayor confianza.
    # (En producción: filtrar por relación de aspecto típica de una patente)
    best = max(candidates, key=lambda d: d["Confidence"])
    return best["Geometry"]["BoundingBox"]


def crop_image(image_bytes, bounding_box, padding=0.05):
    img = Image.open(io.BytesIO(image_bytes))
    width, height = img.size

    left = max(0, (bounding_box["Left"] - padding) * width)
    top = max(0, (bounding_box["Top"] - padding) * height)
    right = min(width, (bounding_box["Left"] + bounding_box["Width"] + padding) * width)
    bottom = min(height, (bounding_box["Top"] + bounding_box["Height"] + padding) * height)

    return img.crop((left, top, right, bottom))


def invoke_sagemaker_ocr(cropped_img):
    buffer = io.BytesIO()
    cropped_img.convert("RGB").save(buffer, format="PNG")
    image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    payload = json.dumps({"image_base64": image_b64})
    response = sagemaker_runtime.invoke_endpoint(
        EndpointName=SAGEMAKER_ENDPOINT_NAME,
        ContentType="application/json",
        Body=payload,
    )
    result = json.loads(response["Body"].read())
    return result["plate_text"]


def apply_consolidation_heuristic(raw_text):
    """Limpieza de ambigüedades típicas de OCR (0/O, 1/I, 8/B) validando
    contra los formatos de patente argentina conocidos."""
    candidate = raw_text.upper().strip()

    if PLATE_REGEX_OLD.match(candidate) or PLATE_REGEX_MERCOSUR.match(candidate):
        return candidate, True

    # Intento de corrección: reemplazos comunes de ambigüedad de caracteres
    swaps = {"0": "O", "O": "0", "1": "I", "I": "1", "8": "B", "B": "8"}
    for i, ch in enumerate(candidate):
        if ch in swaps:
            fixed = candidate[:i] + swaps[ch] + candidate[i + 1:]
            if PLATE_REGEX_OLD.match(fixed) or PLATE_REGEX_MERCOSUR.match(fixed):
                return fixed, True

    return candidate, False  # no matchea ningún formato conocido -> baja confianza


def handler(event, context):
    record = event["Records"][0]["s3"]
    bucket = record["bucket"]["name"]
    key = record["object"]["key"]

    bounding_box = detect_plate_region(bucket, key)
    if bounding_box is None:
        return {"statusCode": 422, "body": "No se detectó región de patente"}

    obj = s3.get_object(Bucket=bucket, Key=key)
    image_bytes = obj["Body"].read()

    cropped = crop_image(image_bytes, bounding_box)
    raw_text = invoke_sagemaker_ocr(cropped)
    plate_text, is_valid_format = apply_consolidation_heuristic(raw_text)

    table = dynamodb.Table(DYNAMODB_TABLE_NAME)
    table.put_item(
        Item={
            "image_key": key,
            "plate_text": plate_text,
            "raw_ocr_text": raw_text,
            "valid_format": is_valid_format,
        }
    )

    return {
        "statusCode": 200,
        "body": json.dumps({"plate_text": plate_text, "valid_format": is_valid_format}),
    }
