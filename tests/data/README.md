# Topology regression fixtures

`closure_bug_ring.npy` is a 60x3 closed ring. The closing edge is 6.07 long;
every other edge is ~1.0. The old simplifier measured `maxdist` over edges
`0..N-2`, so the `2*maxdist` filter skipped the closing segment across four
deletion triangles; the Alexander invariants went `(3,7) -> (1,1)`. An exact
no-pruning reference and the fixed code keep `(3,7)`. The test does not assert
a simplified length (the C++ adds tiny random perturbations internally).

The 2-point mutual regression is generated in `TestSimplificationCorrectness`
from `grow_cubic(500, 11)` seeds 0/1 (second shifted by 100). Public-API
versions of both are in `tests/test_topology_regressions.py`. The fixture is
checked in; the search/reference scripts are development artifacts.
