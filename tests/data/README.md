# Topology regression fixtures

`closure_bug_ring.npy` is a 60x3 closed ring (float64) used by
`TestSimplificationCorrectness`. It is a differential-testing witness for the
old `_simplifyCpp` distance bound:

- the closing edge is 6.07 long while every other edge is ~1.0;
- the shipped bound measured `maxdist` over edges `0..N-2`, excluding the
  closing edge;
- the resulting distance skip jumped over the closing segment while it
  intersected four deletion triangles, changing the Alexander invariants from
  `(3,7)` (trefoil) to `(1,1)` (unknot);
- an exact no-pruning Python reference preserves `(3,7)` on the same input,
  as does the fixed C++ code.

It was produced by a random search over closed random walks and saved
unchanged. The test re-computes the invariants on the raw ring and on the
simplified ring; it does not assert a particular simplified length (the C++
adds tiny random perturbations internally).

The 2-point `mutualSimplify` regression does not need a binary fixture: it is
generated deterministically in `TestSimplificationCorrectness` from
`grow_cubic(500, 11)` with seeds 0 and 1 (second ring shifted by 100), which
returns `(2,2)` on the old code and `(3,3)` on the fixed code.

Regenerate the closure witness search:
`python D:\contris\polychrom-exp\find_simplify_bug.py`.
