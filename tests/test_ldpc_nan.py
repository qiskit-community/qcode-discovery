"""product_sum in ldpc 2.4.1 gives NaN beliefs and a logical error here."""

import numpy as np
from ldpc import BpOsdDecoder
from scipy.sparse import csr_matrix

from evaluation.bb_code import build_bb_code


def test_min_sum_corrects_three_flips():
    code = build_bb_code(12, 12, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
    hz = np.array(code.matrix_z, dtype=np.uint8)
    logical_z = np.array(code.get_logical_ops(), dtype=np.uint8)[16:, 288:]
    error = np.zeros(288, dtype=np.uint8)
    error[[95, 249, 261]] = 1

    decoder = BpOsdDecoder(
        csr_matrix(hz),
        error_rate=0.01,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        max_iter=20,
        osd_method="osd_cs",
        osd_order=7,
    )
    residual = error ^ decoder.decode(hz @ error % 2)

    assert np.isfinite(decoder.log_prob_ratios).all()
    assert not (hz @ residual % 2).any()
    assert not (logical_z @ residual % 2).any()
