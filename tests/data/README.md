# Topology regression fixtures

`closure_bug_ring.npy` is a 60x3 closed ring (float64) used by
`TestSimplificationCorrectness`. It is a differential-testing witness for the
old `_simplifyCpp` distance radius:

- the closing edge is 6.07 long while every other edge is ~1.0;
- the shipped code measured `maxdist` over edges `0..N-2`, excluding the
  closing edge, and filtered candidates with `dist < 2*maxdist` (plus a
  contour skip built on the same bound);
- on four deletion triangles the closing segment's start is 4.4-6.8 away,
  all beyond `2*maxdist = 2`, so the filter excluded it although the segment
  really intersects those triangles; the Alexander invariants changed from
  `(3,7)` (trefoil) to `(1,1)` (unknot);
- an exact no-pruning Python reference (not vendored) preserves `(3,7)` on the
  same input, as does the fixed C++ code.

The ring was produced by a random search over closed random walks and saved
unchanged. The test recomputes the invariants on the raw ring and on the
simplified ring; it does not assert a particular simplified length (the C++
adds tiny random perturbations internally).

The public-API version of these regressions lives in
`tests/test_topology_regressions.py`; the assertions here match it.

The 2-point `mutualSimplify` regression does not need a binary fixture: it is
generated deterministically in `TestSimplificationCorrectness` from
`grow_cubic(500, 11)` with seeds 0 and 1 (second ring shifted by 100), which
returns `(2,2)` on the old code and `(3,3)` on the fixed code.

The fixture is checked in; the search/reference scripts used to find and
validate it are development artifacts, not part of this PR.
