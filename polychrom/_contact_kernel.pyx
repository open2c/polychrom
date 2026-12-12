# distutils: language=c++
# cython: boundscheck=False, wraparound=False
"""Thin wrappers around the threaded C++ contact map kernel (__contact_kernel.h).

Not meant to be used directly: see :class:`polychrom.contactmaps.ContactMapAccumulator`.
"""

from libc.stdint cimport int32_t, int64_t, uint8_t


cdef extern from "__contact_kernel.h" namespace "polychrom_contacts" nogil:
    int accumulate_f "polychrom_contacts::accumulate_contacts<float>"(
        const float *pos, int64_t B, int64_t N, double cutoff, const int32_t *bins,
        const int64_t *row_start, const int64_t *row_members, int64_t nrows,
        const uint8_t *mask, int32_t *M, int nthreads) except +
    int accumulate_d "polychrom_contacts::accumulate_contacts<double>"(
        const double *pos, int64_t B, int64_t N, double cutoff, const int32_t *bins,
        const int64_t *row_start, const int64_t *row_members, int64_t nrows,
        const uint8_t *mask, int32_t *M, int nthreads) except +
    void symmetrize_inplace(int32_t *M, int64_t n, int nthreads) except +


def _check(M, bins, row_start, row_members, mask, B, N):
    nrows = M.shape[0]
    if M.shape[1] != nrows:
        raise ValueError("map must be square")
    if bins.shape[0] != N or row_members.shape[0] != N or row_start.shape[0] != nrows + 1:
        raise ValueError("bins / row_start / row_members do not match the data")
    if mask.shape[0] != B or mask.shape[1] != N:
        raise ValueError("mask must be (number of conformations) x (number of monomers)")


def accumulate_float32(const float[:, :, ::1] pos, double cutoff, const int32_t[::1] bins,
                       const int64_t[::1] row_start, const int64_t[::1] row_members,
                       const uint8_t[:, ::1] mask, int32_t[:, ::1] M, int nthreads):
    cdef int64_t B = pos.shape[0], N = pos.shape[1], nrows = M.shape[0]
    cdef int ret
    if pos.shape[2] != 3:
        raise ValueError("coordinates must be B x N x 3")
    _check(M, bins, row_start, row_members, mask, B, N)
    if B == 0 or N == 0 or nrows == 0:
        return 0
    with nogil:
        ret = accumulate_f(&pos[0, 0, 0], B, N, cutoff, &bins[0], &row_start[0], &row_members[0],
                           nrows, &mask[0, 0], &M[0, 0], nthreads)
    return ret


def accumulate_float64(const double[:, :, ::1] pos, double cutoff, const int32_t[::1] bins,
                       const int64_t[::1] row_start, const int64_t[::1] row_members,
                       const uint8_t[:, ::1] mask, int32_t[:, ::1] M, int nthreads):
    cdef int64_t B = pos.shape[0], N = pos.shape[1], nrows = M.shape[0]
    cdef int ret
    if pos.shape[2] != 3:
        raise ValueError("coordinates must be B x N x 3")
    _check(M, bins, row_start, row_members, mask, B, N)
    if B == 0 or N == 0 or nrows == 0:
        return 0
    with nogil:
        ret = accumulate_d(&pos[0, 0, 0], B, N, cutoff, &bins[0], &row_start[0], &row_members[0],
                           nrows, &mask[0, 0], &M[0, 0], nthreads)
    return ret


def symmetrize(int32_t[:, ::1] M, int nthreads):
    """In-place M = M + M.T (the diagonal is doubled)."""
    cdef int64_t n = M.shape[0]
    if M.shape[1] != n:
        raise ValueError("map must be square")
    if n == 0:
        return
    with nogil:
        symmetrize_inplace(&M[0, 0], n, nthreads)
