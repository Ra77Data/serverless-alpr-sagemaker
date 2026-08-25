# Serverless ALPR — Upgrade con SageMaker (OCR propio)

Evolución del proyecto original: Rekognition sigue detectando la **región**
de la patente, pero la **lectura de caracteres** ahora la hace un modelo
CRNN propio, entrenado y servido con Amazon SageMaker.

```
Imagen → S3 → Lambda → Rekognition (detecta bbox) → recorte →
    SageMaker Endpoint (CRNN propio) → heurística de consolidación → DynamoDB
```

## Por qué este diseño

- **Rekognition** sigue siendo la herramienta correcta para detectar *dónde*
  está el texto en la imagen (rápido, sin entrenamiento).
- **SageMaker con modelo propio** reemplaza la lectura genérica de texto por
  un modelo entrenado específicamente para el problema (patentes argentinas,
  con sus fuentes, ruido y formatos), lo cual es más preciso y controlable
  que depender de un servicio genérico de OCR.
- **Serverless Inference** en el endpoint mantiene la filosofía "100%
  event-driven" del proyecto original: sin costo en reposo, solo se cobra
  por invocación.

## Pasos para implementarlo

### 1. Generar el dataset sintético

```bash
cd data_generation
pip install pillow
python generate_synthetic_plates.py --count 20000 --out ./dataset
```

Sube el resultado a S3:

```bash
aws s3 cp ./dataset s3://<tu-bucket>/alpr-training-data/ --recursive
```

### 2. Entrenar el modelo (SageMaker Training Job)

Desde un notebook de SageMaker Studio o localmente con el SDK:

```python
from sagemaker.pytorch import PyTorch

estimator = PyTorch(
    entry_point="train.py",
    source_dir="training",
    role="<tu-execution-role-arn>",
    framework_version="2.1.0",
    py_version="py310",
    instance_type="ml.m5.xlarge",
    instance_count=1,
    hyperparameters={
        "epochs": 15,
        "batch-size": 64,
        "lr": 1e-3,
        "early-stopping": True,
        "patience": 5,
    },
)

estimator.fit({"train": "s3://<tu-bucket>/alpr-training-data/"})
```

Esto genera un `model.tar.gz` en S3 (contiene `model.pth`). Durante el
entrenamiento se guarda el **mejor** modelo según `val_exact_acc` (no el
último), con early stopping opcional.

### 3. Empaquetar el modelo para inferencia

El artefacto final que SageMaker espera es un `model.tar.gz` con esta estructura
(incluye `ocr_model.py`, el módulo compartido que importa `inference.py`):

```
model.tar.gz
├── model.pth
└── code/
    ├── inference.py
    └── ocr_model.py
```

```bash
cd inference
mkdir -p package/code
cp ../training/model_out/model.pth package/
cp inference.py package/code/
cp ../training/ocr_model.py package/code/
cd package && tar -czf model.tar.gz model.pth code/
aws s3 cp model.tar.gz s3://<tu-bucket>/alpr-model/model.tar.gz
```

### 4. Desplegar el endpoint y la Lambda (IaC)

El `template.yaml` de la raíz ya es autocontenido: despliega el bucket S3
de entrada (con el trigger hacia la Lambda), la Lambda (junto con su rol y
permisos), la tabla DynamoDB, y los recursos de SageMaker (Model,
EndpointConfig serverless y Endpoint). Solo hay que pasar como parámetro
el `ModelDataUrl` del paso 3 y el rol de ejecución de SageMaker:

```bash
sam build
sam deploy \
  --stack-name alpr-full-stack \
  --parameter-overrides \
    "ModelDataUrl=s3://<tu-bucket>/alpr-model/model.tar.gz" \
    "SageMakerExecutionRoleArn=arn:aws:iam::<account-id>:role/SageMakerExecutionRole" \
  --capabilities CAPABILITY_IAM CAPABILITY_NAMED_IAM \
  --resolve-s3
```

### 5. Probar el pipeline end-to-end

La Lambda (`lambda/lambda_handler.py`) ya viene configurada por el template
con las variables de entorno `SAGEMAKER_ENDPOINT_NAME` y
`DYNAMODB_TABLE_NAME`, tomadas automáticamente de los recursos desplegados.

Primero confirma que el endpoint quedó `InService`:

```bash
aws sagemaker describe-endpoint --endpoint-name alpr-crnn-ocr-endpoint
```

Genera una imagen de prueba (el dataset no se versiona en el repo):

```bash
cd data_generation
python generate_synthetic_plates.py --count 1 --out ./test_sample
cd ..
```

Luego sube esa imagen al bucket de entrada (el nombre se obtiene del output
`InputBucketName` del stack). El evento S3 dispara la Lambda automáticamente:

```bash
aws s3 cp ./test_sample/images/plate_000000.png \
  s3://<input-bucket>/incoming/plate_000000.png
```

El resultado queda en DynamoDB:

```bash
aws dynamodb get-item \
  --table-name alpr-plates \
  --key '{"image_key": {"S": "incoming/plate_000000.png"}}'
```

## Tests

La heurística de consolidación y la decodificación CTC tienen tests unitarios
que no requieren credenciales de AWS:

```bash
pip install -r tests/requirements.txt
pytest tests/
```

- `test_consolidation.py` — valida la corrección 0/O, 1/I, 8/B y los formatos
  de patente (viejo y Mercosur).
- `test_decode.py` — valida el colapso CTC greedy y que el vocabulario incluya
  O e I.

## Qué mostrar en el CV / entrevista

- Entrenamiento de un modelo propio (CRNN) end-to-end en SageMaker: dataset,
  Training Job, empaquetado, despliegue en endpoint Serverless Inference.
- Integración de dos servicios de IA distintos en el mismo pipeline
  (Rekognition para detección + modelo propio para reconocimiento).
- IaC completo (SAM) incluyendo recursos de SageMaker, no solo Lambda/S3.
- Métrica real para hablar en entrevista: **exact-match accuracy** en el set
  de validación (se imprime en cada época durante el entrenamiento).

## Qué NO exagerar

Este es un proyecto de portfolio con datos sintéticos, no un sistema
validado contra patentes reales en producción a escala. Es honesto (y
recomendable) aclarar esto si preguntan: demuestra la capacidad de diseñar
y entrenar el pipeline completo, no una precisión productiva certificada
sobre datos reales.

## Changelog

La v2.1 corrige la inconsistencia de vocabulario (O/I), el formato Mercosur,
agrega manejo de errores con DLQ, tests y checkpoints por mejor época.
Ver detalle completo en [CHANGELOG.md](CHANGELOG.md).
