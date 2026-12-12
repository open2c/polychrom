// Contact map kernel: a cell list that accumulates contacts straight into a dense map.
//
// The usual pipeline (find pairs -> sort/unique -> add to map) spends as much time on
// the pair list as on finding the pairs. Here there is no pair list. Every thread owns
// whole rows of the map: a contact (i, j), i < j, is written to row bins[i], and all
// monomers of one row are handled by one thread. So writes never collide and no locks
// or atomics are needed. The lower triangle is filled by symmetrize_inplace at the end.
//
// Threads are plain std::thread (no OpenMP), so it builds wherever the rest of
// polychrom builds.

#ifndef POLYCHROM_CONTACT_KERNEL_H
#define POLYCHROM_CONTACT_KERNEL_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace polychrom_contacts {

// Runs f(i) for i in [0, n) on nthreads threads, handing out chunks dynamically.
template <typename Func> void parallel_for(int64_t n, int64_t chunk, int nthreads, Func f) {
    if (n <= 0) return;
    std::atomic<int64_t> next(0);
    auto work = [&]() {
        for (;;) {
            int64_t s = next.fetch_add(chunk);
            if (s >= n) break;
            int64_t e = std::min(n, s + chunk);
            for (int64_t i = s; i < e; i++) f(i);
        }
    };
    int64_t nchunks = (n + chunk - 1) / chunk;
    int nt = (int)std::min<int64_t>(std::max(nthreads, 1), nchunks);
    std::vector<std::thread> threads;
    for (int t = 1; t < nt; t++) threads.emplace_back(work);
    work();
    for (auto &t : threads) t.join();
}

// pos         : B x N x 3 coordinates (C order)
// bins        : N, row/column of the map for each monomer (0 <= bins[i] < nrows)
// row_start   : nrows + 1, row_members : N -- monomers grouped by bin (CSR)
// mask        : B x N, nonzero = monomer takes part in this conformation
// M           : nrows x nrows map; contact (i<j) adds 1 to M[bins[i], bins[j]]
// Returns 0 on success, 1 if a used coordinate is NaN/inf.
template <typename T>
int accumulate_contacts(const T *pos, int64_t B, int64_t N, double cutoff, const int32_t *bins,
                        const int64_t *row_start, const int64_t *row_members, int64_t nrows,
                        const uint8_t *mask, int32_t *M, int nthreads) {
    if (B <= 0 || N <= 0) return 0;

    struct Grid {
        double lo[3];
        double inv;
        int64_t dim[3];
        int64_t ncell;
    };
    std::vector<Grid> grids(B);
    std::atomic<int> bad(0);

    // Cells are a hair larger than the cutoff, and cell indices are always computed in
    // double with the same expression, so that rounding can never put two monomers that
    // are within the cutoff into non-adjacent cells.
    const double cell0 = cutoff * (1.0 + 1e-6);

    // ---- pass 1: bounding box and grid of every conformation
    parallel_for(B, 1, nthreads, [&](int64_t b) {
        const T *p = pos + b * N * 3;
        const uint8_t *mk = mask + b * N;
        double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
        bool first = true, finite = true;
        for (int64_t i = 0; i < N; i++) {
            if (!mk[i]) continue;
            for (int d = 0; d < 3; d++) {
                double v = (double)p[3 * i + d];
                if (!std::isfinite(v)) finite = false;
                if (first || v < lo[d]) lo[d] = v;
                if (first || v > hi[d]) hi[d] = v;
            }
            first = false;
        }
        Grid &g = grids[b];
        if (!finite) {
            bad.store(1);
            g.ncell = 1;
            g.inv = 0;
            for (int d = 0; d < 3; d++) {
                g.lo[d] = 0;
                g.dim[d] = 1;
            }
            return;
        }
        // An extended polymer has a huge, mostly empty bounding box: grow the cells
        // (which stays correct) until there are at most ~4 cells per monomer.
        double cs = cell0;
        const double maxcells = 4.0 * (double)N + 64.0;
        for (;;) {
            double nc = 1;
            for (int d = 0; d < 3; d++) nc *= std::floor((hi[d] - lo[d]) / cs) + 1.0;
            if (nc <= maxcells) break;
            cs *= 1.26;
        }
        g.inv = 1.0 / cs;
        g.ncell = 1;
        for (int d = 0; d < 3; d++) {
            g.lo[d] = lo[d];
            g.dim[d] = (int64_t)std::floor((hi[d] - lo[d]) * g.inv) + 1;
            g.ncell *= g.dim[d];
        }
    });
    if (bad.load()) return 1;

    int64_t maxc = 0;
    for (int64_t b = 0; b < B; b++) maxc = std::max(maxc, grids[b].ncell);
    const int64_t cw = maxc + 2; // width of one conformation in cstart

    // ---- pass 2: counting sort of the monomers by cell (z is the fastest index)
    std::vector<int32_t> cstart((size_t)(B * cw), 0); // cstart[b][c] .. cstart[b][c+1]
    std::vector<T> spos((size_t)(B * N * 3));         // coordinates, sorted by cell
    std::vector<int32_t> sidx((size_t)(B * N));       // monomer index, sorted by cell
    std::vector<int32_t> cid((size_t)(B * N));        // cell of every monomer

    auto cell_coord = [](double v, double lo, double inv, int64_t dim) {
        int64_t c = (int64_t)((v - lo) * inv);
        return c < 0 ? 0 : (c >= dim ? dim - 1 : c);
    };

    parallel_for(B, 1, nthreads, [&](int64_t b) {
        const T *p = pos + b * N * 3;
        const uint8_t *mk = mask + b * N;
        const Grid &g = grids[b];
        int32_t *cs = cstart.data() + b * cw;
        int32_t *ci = cid.data() + b * N;
        T *sp = spos.data() + b * N * 3;
        int32_t *si = sidx.data() + b * N;
        for (int64_t i = 0; i < N; i++) {
            if (!mk[i]) {
                ci[i] = -1;
                continue;
            }
            int64_t cx = cell_coord((double)p[3 * i], g.lo[0], g.inv, g.dim[0]);
            int64_t cy = cell_coord((double)p[3 * i + 1], g.lo[1], g.inv, g.dim[1]);
            int64_t cz = cell_coord((double)p[3 * i + 2], g.lo[2], g.inv, g.dim[2]);
            int64_t c = (cx * g.dim[1] + cy) * g.dim[2] + cz;
            ci[i] = (int32_t)c;
            cs[c + 2]++;
        }
        for (int64_t c = 0; c < g.ncell; c++) cs[c + 2] += cs[c + 1];
        for (int64_t i = 0; i < N; i++) {
            if (ci[i] < 0) continue;
            int32_t k = cs[ci[i] + 1]++; // after this loop cs[c] is the start of cell c
            sp[3 * k] = p[3 * i];
            sp[3 * k + 1] = p[3 * i + 1];
            sp[3 * k + 2] = p[3 * i + 2];
            si[k] = (int32_t)i;
        }
    });
    std::vector<int32_t>().swap(cid);

    // ---- pass 3: a thread takes a row of the map and adds to it the contacts of the
    // row's monomers from all the conformations
    const T c2 = (T)(cutoff * cutoff);
    int64_t rchunk = std::max<int64_t>(1, std::min<int64_t>(64, nrows / (16 * (int64_t)std::max(nthreads, 1))));
    parallel_for(nrows, rchunk, nthreads, [&](int64_t r) {
        int32_t *row = M + r * nrows;
        const int64_t m0 = row_start[r], m1 = row_start[r + 1];
        if (m0 == m1) return;
        for (int64_t b = 0; b < B; b++) {
            const T *p = pos + b * N * 3;
            const uint8_t *mk = mask + b * N;
            const Grid &g = grids[b];
            const int32_t *cs = cstart.data() + b * cw;
            const T *sp = spos.data() + b * N * 3;
            const int32_t *si = sidx.data() + b * N;
            const int64_t d0 = g.dim[0], d1 = g.dim[1], d2 = g.dim[2];
            for (int64_t m = m0; m < m1; m++) {
                const int64_t i = row_members[m];
                if (!mk[i]) continue;
                const T x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
                const int64_t cx = cell_coord((double)x, g.lo[0], g.inv, d0);
                const int64_t cy = cell_coord((double)y, g.lo[1], g.inv, d1);
                const int64_t cz = cell_coord((double)z, g.lo[2], g.inv, d2);
                const int64_t z0 = std::max<int64_t>(cz - 1, 0), z1 = std::min<int64_t>(cz + 1, d2 - 1);
                const int64_t x1 = std::min<int64_t>(cx + 1, d0 - 1), y1 = std::min<int64_t>(cy + 1, d1 - 1);
                for (int64_t ax = std::max<int64_t>(cx - 1, 0); ax <= x1; ax++) {
                    for (int64_t ay = std::max<int64_t>(cy - 1, 0); ay <= y1; ay++) {
                        const int64_t base = (ax * d1 + ay) * d2;
                        // the (up to) three z-neighbours are contiguous in the sorted order
                        const int32_t k1 = cs[base + z1 + 1];
                        for (int32_t k = cs[base + z0]; k < k1; k++) {
                            const T dx = sp[3 * k] - x, dy = sp[3 * k + 1] - y, dz = sp[3 * k + 2] - z;
                            if (dx * dx + dy * dy + dz * dz <= c2) {
                                const int32_t j = si[k];
                                if (j > i) row[bins[j]]++;
                            }
                        }
                    }
                }
            }
        }
    });
    return 0;
}

// In-place M = M + M.T for a square n x n map (the diagonal is doubled).
inline void symmetrize_inplace(int32_t *M, int64_t n, int nthreads) {
    const int64_t BL = 256;
    const int64_t nb = (n + BL - 1) / BL;
    // block row bi touches blocks (bi, bj) and (bj, bi) with bj >= bi: disjoint across bi
    parallel_for(nb, 1, nthreads, [&](int64_t bi) {
        const int64_t i0 = bi * BL, i1 = std::min(i0 + BL, n);
        for (int64_t j0 = i0; j0 < n; j0 += BL) {
            const int64_t j1 = std::min(j0 + BL, n);
            for (int64_t i = i0; i < i1; i++) {
                for (int64_t j = std::max(j0, i); j < j1; j++) {
                    const int32_t v = M[i * n + j] + M[j * n + i];
                    M[i * n + j] = v;
                    M[j * n + i] = v;
                }
            }
        }
    });
}

} // namespace polychrom_contacts

#endif
