"""
Lambda handler actualizado del sistema ALPR.

Flujo:
  1. Trigger por evento S3 (nueva imagen subida).
  2. Rekognition detecta la región de la patente en la imagen (DetectText,
     usado aquí solo para obtener el bounding box, no el texto).
  3. Se recorta la región detectada.
  4. Se invoca el endpoint de SageMaker (modelo CRNN propio) para leer
     los caracteres de la patente.
  5. Se aplica la heurística de consolidación para limpiar
     ambigüedades (0/O, 1/I, 8/B) según el formato de patente esperado.
  6. Resultado final se guarda en DynamoDB.

Variables de entorno esperadas:
  SAGEMAKER_ENDPOINT_NAME
  DYNAMODB_TABLE_NAME
"""

import base64
import io
import json
import logging
import os

import boto3
from PIL import Image

from plate_utils import apply_consolidation_heuristic

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
rekognition = boto3.client("rekognition")
sagemaker_runtime = boto3.client("sagemaker-runtime")
dynamodb = boto3.resource("dynamodb")

SAGEMAKER_ENDPOINT_NAME = os.environ["SAGEMAKER_ENDPOINT_NAME"]
DYNAMODB_TABLE_NAME = os.environ["DYNAMODB_TABLE_NAME"]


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
    """Invoca el endpoint de SageMaker. Envuelve la llamada en try/except para
    que, si falla (endpoint no InService, throttling, etc.), el error quede
    logueado y se propague de forma controlada en lugar de perderse."""
    buffer = io.BytesIO()
    cropped_img.convert("RGB").save(buffer, format="PNG")
    image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    payload = json.dumps({"image_base64": image_b64})
    try:
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT_NAME,
            ContentType="application/json",
            Body=payload,
        )
    except Exception:
        logger.exception(
            "Error invocando el endpoint SageMaker %s", SAGEMAKER_ENDPOINT_NAME
        )
        raise

    result = json.loads(response["Body"].read())
    return result["plate_text"]


def process_record(record):
    """Procesa un único registro S3 del evento. Devuelve el dict de resultado."""
    bucket = record["s3"]["bucket"]["name"]
    key = record["s3"]["object"]["key"]

    bounding_box = detect_plate_region(bucket, key)
    if bounding_box is None:
        return {"image_key": key, "status": "no_plate_detected"}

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
        "image_key": key,
        "plate_text": plate_text,
        "valid_format": is_valid_format,
    }


def handler(event, context):
    records = event.get("Records", [])
    if not records:
        return {"statusCode": 400, "body": "Evento sin registros S3"}

    results = []
    errors = []
    for record in records:
        try:
            results.append(process_record(record))
        except Exception:
            # Logueamos y seguimos con el resto de registros del evento,
            # en lugar de perder silenciosamente los que no fallaron.
            logger.exception("Error procesando registro S3: %s", record)
            errors.append(record.get("s3", {}).get("object", {}).get("key", "<unknown>"))

    if errors:
        # Fallaron algunos registros: devolvemos 500 para que se pueda detectar
        # la falla y, si se configura, la DLQ capture el evento completo.
        return {
            "statusCode": 500,
            "body": json.dumps({"processed": results, "failed_keys": errors}),
        }

    return {"statusCode": 200, "body": json.dumps({"results": results})}
