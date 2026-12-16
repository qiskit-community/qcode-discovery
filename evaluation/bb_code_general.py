"""General CSS BB-style code construction, including symbol-degenerate lattices.

Deliberately kept out of ``evaluation/bb_code.py``: that module is a WS0
``PROTOCOL_SOURCE_FILES`` entry (its hash is baked into the frozen
verification-pool state in ``results/verification_summary.json``), and
nothing in the WS0 candidate pool calls :func:`build_css_general` -- only
the h-cover enumeration ablation (``scripts/cover_enumeration.py``,
``scripts/generate_cover_seeds.py``) does. Living here instead means
adding or changing this function never touches the WS0 protocol hash.
"""

from __future__ import annotations

from sympy.abc import x, y
from qldpc import codes

from evaluation.bb_code import terms_to_poly


def build_css_general(
    ell: int,
    m: int,
    A_terms: list[tuple[int, int]],
    B_terms: list[tuple[int, int]],
) -> codes.QCCode:
    """Construct a CSS BB-style code, including symbol-degenerate lattices.

    ``build_bb_code`` calls ``codes.BBCode``, which raises when ``ell == 1``
    or ``m == 1`` -- the dropped symbol leaves qldpc with only one free
    variable, and ``BBCode`` requires exactly two.  It also raises on
    *offset-induced* degeneracy: a lift where every exponent happens to
    share the same value along one axis (e.g. ``m~ == 3`` but every term's
    y-exponent is 0), even though ``ell != 1`` and ``m != 1`` literally.

    ``codes.QCCode`` -- the qldpc parent class ``BBCode`` is built on -- only
    requires ``len(orders) >= len(symbols)`` and pads any missing symbol
    with a placeholder, so it accepts both forms of degeneracy directly.
    Verified empirically to produce byte-identical ``matrix_x``/``matrix_z``/
    ``canonical_digest`` to ``build_bb_code`` whenever both symbols are
    present (i.e. it is a strict superset, not an alternate construction),
    so this is used unconditionally rather than branching between a
    hand-rolled circulant path and ``build_bb_code``.

    Args:
        ell: Cyclic group order for x.
        m: Cyclic group order for y.
        A_terms: Monomials [(a1,b1), ...] for polynomial A.
        B_terms: Monomials [(b1,c1), ...] for polynomial B.

    Returns:
        A qldpc QCCode instance (drop-in replacement for BBCode downstream --
        canonical_digest, matrix_x/matrix_z, num_qudits, dimension all work).

    Note:
        qldpc's ``abstract.AbelianGroup`` drops the generator for any
        order-1 cyclic factor, and ``QCCode.__init__`` zips its symbols
        against the (now shorter) generator list *positionally*. If the
        order-1 symbol is listed before the real one, the surviving
        generator is silently misassigned to the trivial symbol and the
        real symbol loses its mapping -- any term that actually uses it
        then raises ``KeyError``. Listing the order-1 symbol last avoids
        this; it does not matter when neither (or both) orders are 1.
    """
    poly_a = terms_to_poly(A_terms)
    poly_b = terms_to_poly(B_terms)
    orders = {y: m, x: ell} if ell == 1 and m != 1 else {x: ell, y: m}
    return codes.QCCode(orders, poly_a, poly_b)
