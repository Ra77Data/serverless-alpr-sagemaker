# Changelog

Todos los cambios notables de este proyecto se documentan en este archivo.

El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/)
y este proyecto adhiere a [Versionado Semántico](https://semver.org/lang/es/).

## [2.1.0] - 2026-08-25

### Fixed

- **Inconsistencia de vocabulario entre modelo y validación**: el CRNN excluía
  las letras `O` e `I` de su vocabulario, pero la regex de validación del Lambda
  (`PLATE_REGEX_OLD`, `PLATE_REGEX_MERCOSUR`) sí las aceptaba. Como el modelo
  nunca podía predecir `O`/`I`, cualquier patente real con esas letras era
  ilegible por diseño. Ahora el vocabulario incluye las 26 letras y el generador
  también las produce.
- **Formato Mercosur incorrecto**: la regex y el generador producían patentes de
  6 caracteres (`2 letras + 3 dígitos + 1 letra`), pero el formato real es de 7
  (`2 letras + 3 dígitos + 2 letras`, ej. `AB123CD`).
- **Falta de manejo de errores en la invocación a SageMaker**: `invoke_sagemaker_ocr`
  no tenía try/except. Un fallo del endpoint (cold start, throttling) propagaba
  la excepción y el registro se perdía silenciosamente.
- **Solo se procesaba el primer registro del evento S3**: `event["Records"][0]`
  ignoraba registros adicionales en un mismo evento.

### Changed

- **Timeout de la Lambda** de 30s a 60s, para tolerar cold starts del endpoint
  Serverless Inference de SageMaker.
- **`train.py` guarda el mejor checkpoint** según `val_exact_acc` (no solo el
  último), y agrega early stopping configurable.
- **Código del modelo consolidado** en un único módulo compartido
  (`training/ocr_model.py`) importado por entrenamiento e inferencia, eliminando
  la duplicación de `CRNN`/`decode_greedy`/`VOCAB`.
- **`torch.load` con `weights_only=True`** en inferencia (hardening de seguridad).
- **Heurística de consolidación extraída** a `lambda/plate_utils.py` (módulo puro,
  testeable sin AWS).

### Added

- **Tests unitarios** para la heurística de consolidación y la decodificación
  CTC greedy (`tests/`).
- **DLQ (SQS)** para eventos fallidos de la Lambda.
- **Cifrado en reposo** (SSE-S3) y **bloqueo de acceso público** en el bucket de
  entrada.

## [2.0.0] - 2026-08-24

### Added

- Versión inicial: pipeline ALPR serverless (S3 → Lambda → Rekognition → SageMaker
  CRNN → DynamoDB), con dataset sintético, Training Job y despliegue SAM.
