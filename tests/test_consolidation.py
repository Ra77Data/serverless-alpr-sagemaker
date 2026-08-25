"""Tests de la heurística de consolidación de texto OCR.

Estos tests validan la lógica de negocio de corrección de ambigüedades
(0/O, 1/I, 8/B) contra los formatos de patente argentina, sin depender
de AWS ni de credenciales.
"""

import sys
import os

# Permite importar plate_utils desde el directorio lambda/ sin instalar el paquete
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lambda"))

from plate_utils import apply_consolidation_heuristic  # noqa: E402


def test_formato_viejo_valido_sin_cambios():
    text, valid = apply_consolidation_heuristic("ABC123")
    assert text == "ABC123"
    assert valid is True


def test_formato_mercosur_valido_sin_cambios():
    text, valid = apply_consolidation_heuristic("AB123CD")
    assert text == "AB123CD"
    assert valid is True


def test_formato_mercosur_incompleto_se_rechaza():
    # Mercosur real tiene 7 caracteres (2+3+2). Con 6 (2+3+1) NO es válido.
    text, valid = apply_consolidation_heuristic("AB123C")
    assert valid is False


def test_normaliza_minusculas_y_espacios():
    text, valid = apply_consolidation_heuristic("  abc123 ")
    assert text == "ABC123"
    assert valid is True


def test_corrige_cero_por_letra_o_en_posicion_de_letra():
    # "AB0123" no es válido (0 donde debería ir una letra), pero
    # reemplazar 0→O en la posición correcta produce "ABO123" (válido).
    text, valid = apply_consolidation_heuristic("AB0123")
    assert text == "ABO123"
    assert valid is True


def test_corrige_uno_por_i_en_mercosur():
    # "AB123C1" no es válido; 1→I en la última posición da "AB123CI" (válido).
    text, valid = apply_consolidation_heuristic("AB123C1")
    assert text == "AB123CI"
    assert valid is True


def test_texto_sin_formato_conocido_devuelve_invalido():
    text, valid = apply_consolidation_heuristic("XYZ!!")
    assert text == "XYZ!!"
    assert valid is False


def test_rechaza_longitud_incorrecta():
    text, valid = apply_consolidation_heuristic("ABC12345")
    assert valid is False
