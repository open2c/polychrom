# distutils: language=c++ 

cimport cython

import numpy as np


cdef extern from "__polymer_math.h":
    long int _getLinkingNumberCpp(int M, double *olddata, int N)
    void _mutualSimplifyCpp ( 
        double *datax1, double *datay1, double *dataz1, int N1,
        double *datax2, double *datay2, double *dataz2, int N2,
        long *ret, int forceGrid
    )
    int _simplifyCpp (double *datax, double *datay, double *dataz, int N, int forceGrid) 
    int _gridSelftestCpp (double *datax, double *datay, double *dataz, int N,
                          double cell, double radius, int moves, int seed, double longLen)




def _as_nx3(data, name):
    """Return a C-contiguous float64 copy shaped (N, 3).

    The documented convention is N x 3.  A 3x3 array is ambiguous (3 points or
    3 coordinates); N x 3 wins, matching the docstrings.  A (3, N) array with
    N != 3 is transposed so the old 3 x N callers keep working.
    """
    arr = np.asarray(data, dtype=np.double)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {arr.shape}")
    if arr.shape[1] == 3:
        return np.array(arr, dtype=np.double, order="C", copy=True)
    if arr.shape[0] == 3:
        return np.array(arr.T, dtype=np.double, order="C", copy=True)
    raise ValueError(f"{name} must be an (N, 3) array, got shape {arr.shape}")


def _grid_selftest(points, cell, radius, moves=0, seed=0, long_len=0.0):
    """Test-only: build the segment-start grid over `points`, apply `moves`
    midpoint moves, and compare every query (grid + overflow, like production)
    against brute force. Returns the number of candidates the grid missed."""
    data = _as_nx3(points, "points")
    cdef double[:] xs = np.array(data[:, 0], dtype=np.double, order="C")
    cdef double[:] ys = np.array(data[:, 1], dtype=np.double, order="C")
    cdef double[:] zs = np.array(data[:, 2], dtype=np.double, order="C")
    if len(xs) == 0:
        return 0
    return _gridSelftestCpp(
        &xs[0], &ys[0], &zs[0], len(xs), float(cell), float(radius), int(moves), int(seed),
        float(long_len)
    )


def getLinkingNumber(data1, data2, randomOffset=True):
    data1 = _as_nx3(data1, "data1")
    data2 = _as_nx3(data2, "data2")
    if randomOffset:
        # _as_nx3 returns a copy, so the caller's arrays are not perturbed
        data1 += np.random.random(data1.shape) * 0.0000001
        data2 += np.random.random(data2.shape) * 0.0000001
    cdef double[:,:] olddata = np.concatenate([data1, data2], axis=0)
    olddata = np.array(olddata, dtype=float, order="C")
    M = len(data1)
    N = len(olddata)

    L = _getLinkingNumberCpp(M, &olddata[0,0], N)
    return L


def mutualSimplify(data1, data2, force_grid=0):
    """a weave.inline wrapper for polymer simplification code
    Calculates a simplified topologically equivalent polymer ring"""

    data1 = _as_nx3(data1, "data1").T
    data2 = _as_nx3(data2, "data2").T

    cdef double[:] datax1 = np.array(data1[0], float, order="C")
    cdef double[:] datay1 = np.array(data1[1], float, order="C")
    cdef double[:] dataz1 = np.array(data1[2], float, order="C")

    cdef double[:] datax2 = np.array(data2[0], float, order="C")
    cdef double[:] datay2 = np.array(data2[1], float, order="C")
    cdef double[:] dataz2 = np.array(data2[2], float, order="C")

    cdef int N1 = len(datax1)
    cdef int N2 = len(datax2)

    cdef long[:] ret = np.array([1, 1], dtype="l")

    _mutualSimplifyCpp(
        &datax1[0], &datay1[0], &dataz1[0], N1,
        &datax2[0], &datay2[0], &dataz2[0], N2,
        &ret[0], int(force_grid))

    data1 = np.array([datax1, datay1, dataz1]).T
    data2 = np.array([datax2, datay2, dataz2]).T

    return data1[:ret[0]], data2[:ret[1]]


def simplifyPolymer(data, force_grid=0):
    """a weave.inline wrapper for polymer simplification code
    Calculates a simplified topologically equivalent polymer ring"""

    data = _as_nx3(data, "data").T
    cdef double[:] datax = np.array(data[0], float, order="C")
    cdef double[:] datay = np.array(data[1], float, order="C")
    cdef double[:] dataz = np.array(data[2], float, order="C")
    
    cdef int N = len(datax)

    new_N = _simplifyCpp(&datax[0], &datay[0], &dataz[0], N, int(force_grid))

    data = np.array([datax, datay, dataz]).T

    return data[:new_N]