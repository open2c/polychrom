"""Regression tests for the topology-preserving analysis functions.

These use the public API only. Run just this file with:
    pytest tests/test_topology_regressions.py -q
"""

import os

import numpy as np

from polychrom.polymer_analyses import (
    alexander_invariants,
    getLinkingNumber,
    mutualSimplify,
    simplifyPolymer,
)
from polychrom.starting_conformations import grow_cubic

data_folder = os.path.join(os.path.dirname(__file__), "data")


def test_simplify_keeps_the_closing_edge_in_the_bound():
    """The saved witness changes (3,7) to (1,1) when the closing edge is skipped."""
    ring = np.load(os.path.join(data_folder, "closure_bug_ring.npy"))
    before = alexander_invariants(ring, simplify=False, rng=np.random.default_rng(0))
    simplified = simplifyPolymer(ring)
    after = alexander_invariants(simplified, simplify=False, rng=np.random.default_rng(1))
    assert before == (3, 7)
    assert after == before


def test_mutual_simplify_keeps_a_triangle():
    """Two far unlinked rings used to come back as 2-point non-polygons."""
    np.random.seed(0)
    ring1 = np.array(grow_cubic(500, 11, legacy_rng=True), dtype=float)
    np.random.seed(1)
    ring2 = np.array(grow_cubic(500, 11, legacy_rng=True), dtype=float) + np.array([100.0, 0, 0])
    ring1, ring2 = mutualSimplify(ring1, ring2)
    assert len(ring1) >= 3
    assert len(ring2) >= 3


def test_three_by_three_arrays_are_points_by_coordinates():
    """A 3-point Nx3 ring must not be transposed; this witness has linking number -1."""
    ring = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.4, 0.9, 0.2]])
    other = np.array(
        [
            [0.96220946, 0.85594737, -1.20449029],
            [0.82137929, -1.33553931, 0.18839431],
            [2.24093650, -0.20676666, -0.37761515],
            [0.14215102, -0.20220307, 0.83699586],
        ]
    )
    assert np.allclose(simplifyPolymer(ring), ring, atol=1e-9)
    assert getLinkingNumber(ring, other, simplify=False, randomOffset=False) == -1


def test_linking_number_is_deterministic_on_degenerate_lattice_data():
    """Parallel projected segments must not turn into NaN-dependent crossings."""
    np.random.seed(0)
    ring1 = np.array(grow_cubic(260, 9), dtype=float)
    np.random.seed(1)
    ring2 = np.array(grow_cubic(260, 9), dtype=float) + np.array([100.0, 0, 0])
    first = getLinkingNumber(ring1, ring2, simplify=False, randomOffset=False)
    second = getLinkingNumber(ring1, ring2, simplify=False, randomOffset=False)
    assert isinstance(first, int)
    assert first == second


def run():
    test_simplify_keeps_the_closing_edge_in_the_bound()
    test_mutual_simplify_keeps_a_triangle()
    test_three_by_three_arrays_are_points_by_coordinates()
    test_linking_number_is_deterministic_on_degenerate_lattice_data()


if __name__ == "__main__":
    run()
