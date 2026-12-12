"""
Tests for C++ polymer topology functions in _polymer_math module.

Maintainer map:

* `TestSimplificationCorrectness` pins the two shipped defects: the closing
  edge must stay in the simplification bound (`data/closure_bug_ring.npy`,
  whose invariants change on the old code), and mutual simplification must
  never return a 2-point non-polygon.
* `TestNx3Convention` pins the documented Nx3 input convention, including the
  ambiguous 3x3 case and the caller-mutation behaviour of randomOffset.
* `TestLinkingGrid`, `TestGrid`, `TestForcedGridTopology` pin the conservative
  candidate grids: exactness against brute force, overflow/mutation handling,
  range guards, and topology preservation when the grid is forced on sparse
  rings (the normal density gate would skip it).
* `TestLinkingNumber`, `TestMutualSimplify`, `TestSimplifyPolymer`,
  `TestAlexanderInvariants`, `TestIntegration` are the pre-existing tests.

The whole file runs in about two seconds: ``pytest tests/test_polymer_math.py -q``.
"""

import os

import numpy as np
import pytest

try:
    from polychrom import _polymer_math  # noqa: F401

    HAS_POLYMER_MATH = True
except ImportError:
    HAS_POLYMER_MATH = False

pytestmark = pytest.mark.skipif(not HAS_POLYMER_MATH, reason="_polymer_math Cython extension not available")


def create_circle(center, radius, n_points=100, axis="z"):
    """Create a circular polymer ring."""
    t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    if axis == "z":
        # Circle in xy-plane
        x = center[0] + radius * np.cos(t)
        y = center[1] + radius * np.sin(t)
        z = np.full_like(t, center[2])
    elif axis == "x":
        # Circle in yz-plane
        x = np.full_like(t, center[0])
        y = center[1] + radius * np.cos(t)
        z = center[2] + radius * np.sin(t)
    elif axis == "y":
        # Circle in xz-plane
        x = center[0] + radius * np.cos(t)
        y = np.full_like(t, center[1])
        z = center[2] + radius * np.sin(t)
    else:
        raise ValueError(f"Invalid axis: {axis}")

    return np.column_stack([x, y, z])


def create_hopf_link(n_points=100):
    """Create a Hopf link (two linked circles with linking number ±1)."""
    # First ring in xy-plane centered at origin
    ring1 = create_circle([0, 0, 0], radius=1, n_points=n_points, axis="z")

    # Second ring in xz-plane, offset and linked through the first
    ring2 = create_circle([0.5, 0, 0], radius=1, n_points=n_points, axis="y")

    return ring1, ring2


def create_unlinked_rings(separation=3, n_points=100):
    """Create two unlinked circles."""
    ring1 = create_circle([0, 0, 0], radius=1, n_points=n_points, axis="z")
    ring2 = create_circle([separation, 0, 0], radius=1, n_points=n_points, axis="z")
    return ring1, ring2


def create_trefoil_knot(n_points=200):
    """Create a trefoil knot (simplest nontrivial knot)."""
    t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = np.sin(t) + 2 * np.sin(2 * t)
    y = np.cos(t) - 2 * np.cos(2 * t)
    z = -np.sin(3 * t)
    return np.column_stack([x, y, z])


class TestLinkingNumber:
    """Test the getLinkingNumber function."""

    def test_unlinked_rings(self):
        """Test that unlinked rings have linking number 0."""
        from polychrom.polymer_analyses import getLinkingNumber

        ring1, ring2 = create_unlinked_rings(separation=5)
        L = getLinkingNumber(ring1, ring2, simplify=False)
        assert L == 0, f"Unlinked rings should have linking number 0, got {L}"

    def test_hopf_link(self):
        """Test that a Hopf link has linking number ±1."""
        from polychrom.polymer_analyses import getLinkingNumber

        ring1, ring2 = create_hopf_link()
        L = getLinkingNumber(ring1, ring2, simplify=False)
        # A Hopf link has linking number exactly +-1 (sign depends on
        # orientation). The old C code returned 2x the true value: it summed
        # signed crossings without halving.
        assert abs(L) == 1, f"Hopf link must have |linking number| = 1, got {L}"

    def test_hopf_link_sign(self):
        """Test the Hopf link sign against the right-hand rule."""
        from polychrom.polymer_analyses import getLinkingNumber

        # ring1 runs counter-clockwise seen from +z, so its disk has normal +z.
        # ring2 = (0.5 + cos t, 0, sin t) pierces that disk once, at t = pi
        # (x = -0.5), moving along -z. The Gauss linking number is therefore -1.
        ring1, ring2 = create_hopf_link()
        assert getLinkingNumber(ring1, ring2, simplify=False) == -1
        assert getLinkingNumber(ring1, ring2[::-1], simplify=False) == 1

    def test_simplify_preserves_linking(self):
        """Test that simplification preserves linking number."""
        from polychrom.polymer_analyses import getLinkingNumber

        ring1, ring2 = create_hopf_link(n_points=200)

        # Calculate with and without simplification
        L_no_simp = getLinkingNumber(ring1, ring2, simplify=False)
        L_with_simp = getLinkingNumber(ring1, ring2, simplify=True)

        assert L_no_simp == L_with_simp, f"Simplification changed linking number: {L_no_simp} -> {L_with_simp}"

    def test_linking_number_symmetric(self):
        """Test that L(A,B) = L(B,A)."""
        from polychrom.polymer_analyses import getLinkingNumber

        ring1, ring2 = create_hopf_link()
        L12 = getLinkingNumber(ring1, ring2, simplify=False)
        L21 = getLinkingNumber(ring2, ring1, simplify=False)

        assert L12 == L21, f"Linking number should be symmetric: {L12} != {L21}"

    def test_double_linked(self):
        """Test rings with linking number 2."""
        from polychrom.polymer_analyses import getLinkingNumber

        # Create two properly linked rings
        # First ring in xy-plane
        t1 = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        ring1 = np.column_stack([2 * np.cos(t1), 2 * np.sin(t1), np.zeros_like(t1)])

        # Second ring that passes through the first twice
        t2 = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        ring2 = np.column_stack([np.cos(t2), np.sin(t2), 0.5 * np.cos(2 * t2)])  # Goes up and down twice

        L = getLinkingNumber(ring1, ring2, simplify=True)
        # Just verify it calculates without error - exact value depends on construction
        assert isinstance(L, (int, np.integer)), "Linking number should be an integer"


class TestMutualSimplify:
    """Test the mutualSimplify function."""

    def test_simplify_unlinked(self):
        """Test that unlinked rings simplify to small sizes."""
        from polychrom.polymer_analyses import mutualSimplify

        ring1, ring2 = create_unlinked_rings(separation=5, n_points=100)
        simp1, simp2 = mutualSimplify(ring1, ring2)

        # Unlinked rings should simplify to very few points (typically 3-4)
        assert len(simp1) < 10, f"Unlinked ring 1 didn't simplify enough: {len(simp1)} points"
        assert len(simp2) < 10, f"Unlinked ring 2 didn't simplify enough: {len(simp2)} points"

    def test_simplify_linked(self):
        """Test that linked rings simplify but maintain structure."""
        from polychrom.polymer_analyses import mutualSimplify

        ring1, ring2 = create_hopf_link(n_points=100)
        simp1, simp2 = mutualSimplify(ring1, ring2)

        # Linked rings should simplify but not as much as unlinked
        assert len(simp1) < len(ring1), "Ring 1 should be simplified"
        assert len(simp2) < len(ring2), "Ring 2 should be simplified"
        assert len(simp1) >= 3, "Simplified ring 1 needs at least 3 points"
        assert len(simp2) >= 3, "Simplified ring 2 needs at least 3 points"

    def test_simplify_preserves_linking_direct(self):
        """Test that mutual simplification preserves linking number."""
        from polychrom.polymer_analyses import getLinkingNumber, mutualSimplify

        ring1, ring2 = create_hopf_link(n_points=150)

        # Get linking before simplification
        L_before = getLinkingNumber(ring1, ring2, simplify=False)

        # Simplify
        simp1, simp2 = mutualSimplify(ring1, ring2)

        # Get linking after simplification
        L_after = getLinkingNumber(simp1, simp2, simplify=False)

        assert L_before == L_after, f"Mutual simplification changed linking: {L_before} -> {L_after}"


class TestSimplifyPolymer:
    """Test the simplifyPolymer function."""

    def test_simplify_circle(self):
        """Test that a simple circle simplifies to few points."""
        from polychrom.polymer_analyses import simplifyPolymer

        circle = create_circle([0, 0, 0], radius=1, n_points=100)
        simplified = simplifyPolymer(circle)

        # No stale-buffer garbage rows (regression test for the old
        # _simplifyCpp bug that leaked zero-padded points into the output)
        assert np.any(simplified != 0, axis=1).all(), "Output contains garbage zero rows"

        # An unknotted circle should simplify to very few points
        assert len(simplified) < 10, f"Simple circle didn't simplify enough: {len(simplified)} points"
        assert len(simplified) >= 3, "Need at least 3 points for a valid polygon"

    def test_simplify_trefoil(self):
        """Test that a trefoil knot simplifies but maintains structure."""
        from polychrom.polymer_analyses import simplifyPolymer

        trefoil = create_trefoil_knot(n_points=200)
        simplified = simplifyPolymer(trefoil)

        # A knotted polymer must reduce, but can never drop below the
        # trefoil's stick number of 6 (the simplification is topology-preserving)
        assert len(simplified) < len(trefoil), "Trefoil should be simplified"
        assert len(simplified) >= 6, "Trefoil cannot be represented by fewer than 6 segments"
        assert len(simplified) <= 30, f"Trefoil should simplify well below 30 points, got {len(simplified)}"

    def test_simplify_small_polymer(self):
        """Test that small polymers are handled correctly."""
        from polychrom.polymer_analyses import simplifyPolymer

        # 3-point polymer (minimum): a triangle is already the minimal
        # closed polygon and must come back unchanged
        small = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.5, 0]])
        simplified = simplifyPolymer(small)
        assert len(simplified) == 3, f"Minimal triangle must be returned unchanged, got {len(simplified)} points"

    def test_simplify_input_validation(self):
        """Test input validation for simplifyPolymer."""
        from polychrom.polymer_analyses import simplifyPolymer

        # Too few points
        with pytest.raises(ValueError, match="at least 3 monomers"):
            simplifyPolymer(np.array([[0, 0, 0], [1, 0, 0]]))

        # Wrong dimensions
        with pytest.raises(ValueError, match="Nx3 array"):
            simplifyPolymer(np.array([[0, 0], [1, 0], [0.5, 0.5]]))

    def test_simplify_preserves_3d_structure(self):
        """Test that simplification maintains some structure."""
        from polychrom.polymer_analyses import simplifyPolymer

        # Create a more complex 3D knot-like structure
        t = np.linspace(0, 6 * np.pi, 200, endpoint=False)
        # Trefoil-like parametrization in 3D
        x = np.sin(t) + 2 * np.sin(2 * t)
        y = np.cos(t) - 2 * np.cos(2 * t)
        z = -np.sin(3 * t)
        knot = np.column_stack([x, y, z])

        simplified = simplifyPolymer(knot)

        # Remove zero-padded rows
        nonzero_mask = np.any(simplified != 0, axis=1)
        simplified_actual = simplified[nonzero_mask]

        # For a knotted structure, simplification should maintain some complexity
        assert len(simplified_actual) > 5, f"Complex 3D knot oversimplified to {len(simplified_actual)} points"

        # Check that all three dimensions are utilized
        x_range = simplified_actual[:, 0].max() - simplified_actual[:, 0].min()
        y_range = simplified_actual[:, 1].max() - simplified_actual[:, 1].min()
        z_range = simplified_actual[:, 2].max() - simplified_actual[:, 2].min()

        assert x_range > 0.1, "X dimension collapsed"
        assert y_range > 0.1, "Y dimension collapsed"
        assert z_range > 0.1, "Z dimension collapsed"


class TestIntegration:
    """Integration tests for the topology functions."""

    def test_full_pipeline(self):
        """Test the full pipeline: create, simplify, compute linking."""
        from polychrom.polymer_analyses import (
            getLinkingNumber,
            mutualSimplify,
            simplifyPolymer,
        )

        # Create complex linked structure
        ring1, ring2 = create_hopf_link(n_points=200)

        # Add noise to make it more realistic
        ring1 += np.random.randn(*ring1.shape) * 0.01
        ring2 += np.random.randn(*ring2.shape) * 0.01

        # Test full pipeline with simplification
        L_full = getLinkingNumber(ring1, ring2, simplify=True, verbose=False)
        assert L_full != 0, "Full pipeline should preserve non-zero linking"

        # Test individual simplification
        simp1 = simplifyPolymer(ring1)
        simp2 = simplifyPolymer(ring2)
        assert len(simp1) < len(ring1)
        assert len(simp2) < len(ring2)

    def test_robustness_to_noise(self):
        """Test that functions are robust to numerical noise."""
        from polychrom.polymer_analyses import getLinkingNumber

        ring1, ring2 = create_hopf_link(n_points=50)

        # Get baseline linking number
        L_base = getLinkingNumber(ring1, ring2, simplify=True)

        # Add different levels of noise
        for noise_level in [1e-6, 1e-4, 1e-2]:
            r1_noise = ring1 + np.random.randn(*ring1.shape) * noise_level
            r2_noise = ring2 + np.random.randn(*ring2.shape) * noise_level

            L = getLinkingNumber(r1_noise, r2_noise, simplify=True)
            assert L == L_base, f"Linking number changed with noise level {noise_level}: {L} != {L_base}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestAlexanderInvariants:
    """Tests for polymer_analyses.alexander_invariants."""

    def test_reference_knots(self):
        from polychrom.polymer_analyses import alexander_invariants

        rng = np.random.default_rng(0)
        s = np.linspace(0, 2 * np.pi, 600, endpoint=False)

        def torus_knot(p, q):
            r = 2 + np.cos(q * s)
            return np.stack([r * np.cos(p * s), r * np.sin(p * s), -np.sin(q * s)], axis=1)

        circle = np.stack([np.cos(s), np.sin(s), 0 * s], axis=1)
        fig8 = np.stack(
            [(2 + np.cos(2 * s)) * np.cos(3 * s), (2 + np.cos(2 * s)) * np.sin(3 * s), np.sin(4 * s)], axis=1
        )
        assert alexander_invariants(circle, rng=rng) == (1, 1)
        assert alexander_invariants(torus_knot(2, 3), rng=rng) == (3, 7)
        assert alexander_invariants(fig8, rng=rng) == (5, 11)
        assert alexander_invariants(torus_knot(2, 5), rng=rng) == (5, 31)

    def test_grow_cubic_rings_unknotted(self):
        """grow_cubic rings are unknotted by construction: no false positives."""
        from polychrom.polymer_analyses import alexander_invariants
        from polychrom.starting_conformations import grow_cubic

        rng = np.random.default_rng(1)
        for _ in range(3):
            ring = np.array(grow_cubic(400, 9), dtype=float)
            assert alexander_invariants(ring, rng=rng) == (1, 1)

    def test_input_validation(self):
        from polychrom.polymer_analyses import alexander_invariants

        with pytest.raises(ValueError):
            alexander_invariants(np.zeros((10, 2)))


def _lk_bruteforce(a, b):
    """Vectorized port of __polymer_math.cpp intersectValue over all pairs; L/2."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    p1, v1 = a, np.roll(a, -1, axis=0) - a
    p2, v2 = b, np.roll(b, -1, axis=0) - b
    P1, V1 = p1[:, None, :], v1[:, None, :]
    P2, V2 = p2[None, :, :], v2[None, :, :]
    v2xp2, v2xp1, v2xv1 = np.cross(V2, P2), np.cross(V2, P1), np.cross(V2, V1)
    v1xp1, v1xp2, v1xv2 = np.cross(V1, P1), np.cross(V1, P2), np.cross(V1, V2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (v2xp2[..., 2] - v2xp1[..., 2]) / v2xv1[..., 2]
        t2 = (v1xp1[..., 2] - v1xp2[..., 2]) / v1xv2[..., 2]
    valid = (t1 >= 0) & (t1 <= 1) & (t2 >= 0) & (t2 <= 1)
    sign = np.where(v1xv2[..., 2] >= 0, 1, -1)
    with np.errstate(invalid="ignore", over="ignore"):
        z1 = P1[..., 2] + t1 * V1[..., 2]
        z2 = P2[..., 2] + t2 * V2[..., 2]
        contrib = np.where(z1 >= z2, sign, -sign)
    return int(int(np.where(valid, contrib, 0).sum()) / 2)


class TestNx3Convention:
    """3x3 arrays are Nx3 (the documented contract), not 3xN."""

    TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.4, 0.9, 0.2]])
    # true linking number -1; the old wrapper transposed TRI and returned 0
    SQ = np.array(
        [
            [0.96220946, 0.85594737, -1.20449029],
            [0.82137929, -1.33553931, 0.18839431],
            [2.24093650, -0.20676666, -0.37761515],
            [0.14215102, -0.20220307, 0.83699586],
        ]
    )

    def test_three_point_ring_is_nx3(self):
        """A 3-point Nx3 triangle must round-trip, not come back transposed."""
        from polychrom.polymer_analyses import simplifyPolymer

        out = simplifyPolymer(self.TRI)
        assert out.shape == (3, 3)
        assert np.allclose(out, self.TRI, atol=1e-9)

    def test_linking_number_three_point_ring(self):
        """3x3 witness: true LK is -1; the old transpose returned 0."""
        from polychrom.polymer_analyses import getLinkingNumber

        assert _lk_bruteforce(self.TRI, self.SQ) == -1
        assert getLinkingNumber(self.TRI, self.SQ, simplify=False, randomOffset=False) == -1

    def test_mutual_simplify_three_point_ring(self):
        """3-point mutual input must not be transposed or dropped."""
        from polychrom.polymer_analyses import mutualSimplify

        far_square = np.array([[2.0, 0, 0], [3.0, 0, 0], [3.0, 1, 0], [2.0, 1, 0]])
        a, b = mutualSimplify(self.TRI, far_square)
        # every returned point is one of the input vertices (no transpose)
        assert len(a) == 3
        dists = np.linalg.norm(a[:, None, :] - self.TRI[None, :, :], axis=2)
        assert dists.min(axis=1).max() < 1e-9
        dists_b = np.linalg.norm(b[:, None, :] - far_square[None, :, :], axis=2)
        assert dists_b.min(axis=1).max() < 1e-9

    def test_get_linking_number_does_not_mutate_input(self):
        """randomOffset must not perturb the caller's arrays."""
        from polychrom.polymer_analyses import getLinkingNumber

        a, b = self.TRI.copy(), self.SQ.copy()
        getLinkingNumber(a, b, simplify=False, randomOffset=True)
        assert np.array_equal(a, self.TRI)
        assert np.array_equal(b, self.SQ)


class TestSimplificationCorrectness:
    """The shipped distance skip can miss the closing edge; mutualSimplify
    can return a 2-point non-polygon."""

    def test_simplify_long_closure_matches_exact_reference(self):
        """Saved witness: the old bound skipped the 6-long closing edge and changed the invariants."""
        from polychrom.polymer_analyses import alexander_invariants, simplifyPolymer

        path = os.path.join(os.path.dirname(__file__), "data", "closure_bug_ring.npy")
        ring = np.load(path)
        before = alexander_invariants(ring, simplify=False, rng=np.random.default_rng(0))
        simplified = simplifyPolymer(ring)
        after = alexander_invariants(simplified, simplify=False, rng=np.random.default_rng(1))
        assert before == after

    def test_mutual_simplify_never_below_triangle(self):
        """Two unlinked lattice rings used to compact to (2,2); a ring needs 3 points."""
        from polychrom.polymer_analyses import mutualSimplify
        from polychrom.starting_conformations import grow_cubic

        np.random.seed(0)
        a = np.array(grow_cubic(500, 11, legacy_rng=True), dtype=float)
        np.random.seed(1)
        b = np.array(grow_cubic(500, 11, legacy_rng=True), dtype=float) + np.array([100.0, 0, 0])
        ra, rb = mutualSimplify(a, b)
        assert len(ra) >= 3 and len(rb) >= 3


class TestLinkingGrid:
    """The projected-crossing sum must match the brute-force port, including
    degenerate projected pairs (ignored by both)."""

    def test_linking_matches_bruteforce(self):
        """Grid and full-scan paths must equal the brute-force crossing sum."""
        from polychrom.polymer_analyses import getLinkingNumber

        rng = np.random.default_rng(0)
        # large enough to take the grid path (K >= 256)
        for _ in range(5):
            a = rng.normal(size=(270, 3))
            b = rng.normal(size=(260, 3))
            assert getLinkingNumber(a, b, simplify=False, randomOffset=False) == _lk_bruteforce(a, b)
        # small pairs take the full scan
        for _ in range(20):
            n, k = int(rng.integers(8, 40)), int(rng.integers(8, 40))
            a = rng.normal(size=(n, 3))
            b = rng.normal(size=(k, 3))
            assert getLinkingNumber(a, b, simplify=False, randomOffset=False) == _lk_bruteforce(a, b)

    def test_linking_grid_degenerate_and_long_bbox(self):
        """cell=0 and oversized bboxes fall back without changing the sum."""
        from polychrom.polymer_analyses import getLinkingNumber

        rng = np.random.default_rng(1)
        a = rng.normal(size=(260, 3))
        b = np.zeros((260, 3))  # all points identical: cell size 0
        assert getLinkingNumber(a, b, simplify=False, randomOffset=False) == 0
        # one very long projected edge must go through the overflow path
        b = rng.normal(size=(260, 3))
        b[-1] = b[0] + np.array([1e6, 1e6, 0.0])
        assert getLinkingNumber(a, b, simplify=False, randomOffset=False) == _lk_bruteforce(a, b)

    def test_linking_degenerate_projection_matches_full_scan(self):
        """Parallel/collinear projected pairs follow the same NaN-ignoring rule as the full scan."""
        from polychrom.polymer_analyses import getLinkingNumber
        from polychrom.starting_conformations import grow_cubic

        # axis-aligned lattice rings: many projected segments are parallel, so
        # the zero/NaN denominator path is exercised with the default-offset
        # randomOffset=False
        np.random.seed(0)
        a = np.array(grow_cubic(260, 9), dtype=float)
        np.random.seed(1)
        b = np.array(grow_cubic(260, 9), dtype=float) + 100.0
        assert getLinkingNumber(a, b, simplify=False, randomOffset=False) == _lk_bruteforce(a, b)

    def test_linking_grid_extreme_offset_does_not_hang(self):
        """Finite extreme offsets must not overflow the int64 cell index (used to hang)."""
        from polychrom.polymer_analyses import getLinkingNumber

        rng = np.random.default_rng(0)
        a = rng.normal(size=(300, 3))
        t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
        b = np.column_stack([1e-8 * np.cos(t), 1e-8 * np.sin(t), np.zeros_like(t)])
        b[-1] = np.array([-1e11, 0.0, 0.0])
        # At this scale every bbox spans >16 cells and some indices exceed the
        # int64 guard; the double span/absolute checks must send them to the
        # overflow/full-scan path instead of wrapping into an endless loop.
        assert isinstance(getLinkingNumber(a, b, simplify=False, randomOffset=False), int)

    def test_three_by_n_input_is_transposed(self):
        """Unambiguous 3xN input is still accepted."""
        from polychrom.polymer_analyses import getLinkingNumber

        rng = np.random.default_rng(0)
        a = rng.normal(size=(4, 3))
        b = rng.normal(size=(5, 3))
        assert getLinkingNumber(a, b, simplify=False, randomOffset=False) == getLinkingNumber(
            a.T, b.T, simplify=False, randomOffset=False
        )


class TestGrid:
    """The candidate grid loses no segment within the query radius; overflow
    segments are always scanned (like production)."""

    def test_grid_candidates_complete_after_moves(self):
        """Every point within the query radius is returned after midpoint moves."""
        from polychrom import _polymer_math as pm

        rng = np.random.default_rng(0)
        for _ in range(10):
            pts = rng.normal(size=(300, 3)) * 5
            assert pm._grid_selftest(pts, cell=1.0, radius=2.0, moves=50, seed=1) == 0

    def test_grid_overflow_and_moves(self):
        """Overflow segments are scanned, including ones created by a move."""
        from polychrom import _polymer_math as pm

        rng = np.random.default_rng(2)
        for _ in range(5):
            pts = rng.normal(size=(300, 3)) * 5
            lens = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
            long_len = float(np.median(lens) * 0.5)  # many segments overflow
            assert pm._grid_selftest(pts, cell=1.0, radius=2.0, moves=50, seed=1, long_len=long_len) == 0

    def test_grid_infeasible_radius_falls_back(self):
        """A finite radius/cell beyond int64 must fall back, not wrap to LLONG_MIN."""
        from polychrom import _polymer_math as pm

        pts = np.random.default_rng(5).normal(size=(50, 3))
        assert pm._grid_selftest(pts, cell=1e-9, radius=1e12) == 0

    def test_mixed_scale_simplify_uses_fallback(self):
        """The production grid path must survive a finite mixed-scale input."""
        from polychrom import _polymer_math as pm

        t = np.linspace(0, 2 * np.pi, 2100, endpoint=False)
        ring = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
        ring[0] = [1e18, 0.0, 0.0]
        ring[1] = [1e18, 1e18, 0.0]
        ring[2] = [1e18, 0.0, 1e18]
        out = pm.simplifyPolymer(ring)  # N >= 2048: grid setup, infeasible radius
        assert len(out) >= 3

    def test_grid_degenerate(self):
        """Zero-size, 1-point, 1e9/1e-9 and 1e18/1e-18 inputs stay complete."""
        from polychrom import _polymer_math as pm

        assert pm._grid_selftest(np.zeros((17, 3)), cell=1.0, radius=1.0) == 0
        assert pm._grid_selftest(np.zeros((17, 3)), cell=1e-9, radius=0.0) == 0
        assert pm._grid_selftest(np.array([[0.0, 0, 0]]), cell=1.0, radius=1.0) == 0
        big = np.random.default_rng(1).normal(size=(50, 3)) * 1e9
        assert pm._grid_selftest(big, cell=1e8, radius=2e8) == 0
        tiny = np.random.default_rng(2).normal(size=(50, 3)) * 1e-9
        assert pm._grid_selftest(tiny, cell=1e-9, radius=2e-9) == 0
        huge = np.random.default_rng(3).normal(size=(50, 3)) * 1e18
        assert pm._grid_selftest(huge, cell=1.0, radius=2.0) == 0
        minuscule = np.random.default_rng(4).normal(size=(50, 3)) * 1e-18
        assert pm._grid_selftest(minuscule, cell=1e-18, radius=2e-18) == 0


class TestForcedGridTopology:
    """Force the candidate grid on rings that would normally take the sparse
    distance skip, and check that topology is still preserved."""

    def test_forced_grid_simplify_preserves_trefoil(self):
        """Force the grid on a trefoil; the knot type must survive shrinking N across sweeps."""
        from polychrom import _polymer_math as pm
        from polychrom.polymer_analyses import alexander_invariants

        knot = create_trefoil_knot(n_points=200)
        assert alexander_invariants(knot, simplify=False, rng=np.random.default_rng(0)) == (3, 7)
        simplified = pm.simplifyPolymer(knot, force_grid=1)
        simplified = simplified + np.random.default_rng(1).normal(scale=1e-9, size=simplified.shape)
        assert alexander_invariants(simplified, simplify=False, rng=np.random.default_rng(2)) == (3, 7)

    def test_forced_grid_mutual_preserves_hopf(self):
        """Force the grid on a Hopf link; the linking number must survive."""
        from polychrom import _polymer_math as pm
        from polychrom.polymer_analyses import getLinkingNumber

        a, b = create_hopf_link(n_points=100)
        before = getLinkingNumber(a, b, simplify=False, randomOffset=True)
        for _ in range(50):
            la, lb = len(a), len(b)
            a, b = pm.mutualSimplify(a, b, force_grid=1)
            b, a = pm.mutualSimplify(b, a, force_grid=1)
            if len(a) == la and len(b) == lb:
                break
        assert getLinkingNumber(a, b, simplify=False, randomOffset=True) == before

    def test_forced_grid_handles_overflow_segment(self):
        """Force the grid on a ring with one very long edge (overflow path)."""
        from polychrom import _polymer_math as pm

        rng = np.random.default_rng(6)
        ring = rng.normal(size=(300, 3))
        ring[-1] = ring[-2] + np.array([0.0, 0.0, 100.0])
        out = pm.simplifyPolymer(ring, force_grid=1)
        assert len(out) >= 3
