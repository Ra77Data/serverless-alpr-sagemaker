"""
Heurística de consolidación de texto OCR para patentes argentinas.

Módulo puro (sin dependencias de AWS) para poder testearlo en unit tests
sin necesidad de credenciales ni de simular boto3.
"""

import re

# Formatos válidos de patente argentina
# Viejo: 3 letras + 3 dígitos (ABC123)
# Mercosur: 2 letras + 3 dígitos + 2 letras (AB123CD) — 7 caracteres
PLATE_REGEX_OLD = re.compile(r"^[A-Z]{3}[0-9]{3}$")
PLATE_REGEX_MERCOSUR = re.compile(r"^[A-Z]{2}[0-9]{3}[A-Z]{2}$")

# Reemplazos comunes de ambigüedad de caracteres OCR
SWAPS = {"0": "O", "O": "0", "1": "I", "I": "1", "8": "B", "B": "8"}


def apply_consolidation_heuristic(raw_text):
    """Limpieza de ambigüedades típicas de OCR (0/O, 1/I, 8/B) validando
    contra los formatos de patente argentina conocidos.

    Devuelve una tupla (texto_limpio, es_formato_valido).
    """
    candidate = raw_text.upper().strip()

    if PLATE_REGEX_OLD.match(candidate) or PLATE_REGEX_MERCOSUR.match(candidate):
        return candidate, True

    # Intento de corrección: reemplazos comunes de ambigüedad de caracteres
    for i, ch in enumerate(candidate):
        if ch in SWAPS:
            fixed = candidate[:i] + SWAPS[ch] + candidate[i + 1:]
            if PLATE_REGEX_OLD.match(fixed) or PLATE_REGEX_MERCOSUR.match(fixed):
                return fixed, True

    return candidate, False  # no matchea ningún formato conocido -> baja confianza
