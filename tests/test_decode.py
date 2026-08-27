"""Tests de la decodificación greedy CTC.

Validan que `decode_greedy` colapse correctamente los caracteres repetidos
y elimine los blanks de CTC.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import torch  # noqa: E402

from ocr_model import VOCAB, CHAR2IDX, decode_greedy  # noqa: E402


def _logits_from_indices(sequences):
    """Construye un tensor de logits (T, B, C) a partir de listas de índices.

    Para cada timestep, el índice deseado recibe un logit alto para que
    argmax lo seleccione.
    """
    T = len(sequences[0])
    B = len(sequences)
    C = len(VOCAB)
    logits = torch.zeros(T, B, C)
    for b, seq in enumerate(sequences):
        for t, idx in enumerate(seq):
            logits[t, b, idx] = 10.0
    return logits


def test_decodifica_secuencia_simple():
    # "A", "A" (repetida), blank, "B", "C" -> "ABC"
    seq = [CHAR2IDX["A"], CHAR2IDX["A"], CHAR2IDX["<blank>"], CHAR2IDX["B"], CHAR2IDX["C"]]
    logits = _logits_from_indices([seq])
    assert decode_greedy(logits) == ["ABC"]


def test_elimina_blanks_intermedios():
    # blank, "X", blank, "Y", blank -> "XY"
    seq = [
        CHAR2IDX["<blank>"],
        CHAR2IDX["X"],
        CHAR2IDX["<blank>"],
        CHAR2IDX["Y"],
        CHAR2IDX["<blank>"],
    ]
    logits = _logits_from_indices([seq])
    assert decode_greedy(logits) == ["XY"]


def test_decodifica_batch_completo():
    # Batch de 2 secuencias
    seq1 = [CHAR2IDX["A"], CHAR2IDX["B"], CHAR2IDX["1"], CHAR2IDX["2"], CHAR2IDX["3"]]
    seq2 = [CHAR2IDX["A"], CHAR2IDX["B"], CHAR2IDX["1"], CHAR2IDX["2"], CHAR2IDX["3"], CHAR2IDX["C"], CHAR2IDX["D"]]
    # Ambas deben tener el mismo T; paddeamos seq1 con blanks
    seq1_padded = seq1 + [CHAR2IDX["<blank>"]] * (len(seq2) - len(seq1))
    logits = _logits_from_indices([seq1_padded, seq2])
    assert decode_greedy(logits) == ["AB123", "AB123CD"]


def test_vocabulario_incluye_o_e_i():
    # Regression test: el vocabulario debe incluir O e I (ver auditoría).
    assert "O" in VOCAB
    assert "I" in VOCAB
