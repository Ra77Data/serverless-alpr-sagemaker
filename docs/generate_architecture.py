"""
Genera el diagrama de arquitectura del proyecto ALPR (PNG estilo AWS).

Dependencias:
    pip install diagrams
    brew install graphviz   # provee el binario 'dot'

Uso:
    python docs/generate_architecture.py
    # genera docs/architecture.png
"""

import os

from diagrams import Diagram, Edge, Cluster
from diagrams.aws.compute import Lambda
from diagrams.aws.storage import S3
from diagrams.aws.ml import Sagemaker, Rekognition
from diagrams.aws.database import Dynamodb
from diagrams.aws.integration import SQS

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(OUT_DIR, "architecture.png")

graph_attr = {
    "fontsize": "22",
    "bgcolor": "white",
    "pad": "0.5",
    "splines": "ortho",
}

node_attr = {
    "fontsize": "14",
    "fontname": "Helvetica",
}

with Diagram(
    "Serverless ALPR — Arquitectura (v2.1)",
    filename=OUT_PATH.replace(".png", ""),
    outformat="png",
    direction="LR",
    show=False,
    graph_attr=graph_attr,
    node_attr=node_attr,
):
    input_bucket = S3("Bucket de entrada\n(alpr-input-*)")

    with Cluster("Pipeline de procesamiento"):
        fn = Lambda("alpr-lambda\n(orquesta el flujo)")

        with Cluster("Detección (Rekognition)"):
            rek = Rekognition("DetectText\n→ bounding box")

        with Cluster("Reconocimiento (modelo propio)"):
            sm = Sagemaker("Endpoint Serverless\nCRNN (OCR)")

        tbl = Dynamodb("alpr-plates\n(resultados)")

    dlq = SQS("DLQ\n(eventos fallidos)")

    # Flujo principal
    input_bucket >> Edge(label="s3:ObjectCreated") >> fn
    fn >> Edge(label="detect_text") >> rek
    fn >> Edge(label="crop + base64") >> sm
    fn >> Edge(label="put_item") >> tbl

    # Camino de error
    fn >> Edge(label="on error", color="red") >> dlq

print(f"Diagrama generado en: {OUT_PATH}")
