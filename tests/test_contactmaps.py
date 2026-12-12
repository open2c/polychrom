import numpy as np

np.random.seed(42)

import pytest

import polychrom.contactmaps as cm
import polychrom.polymer_analyses as polymer_analyses
from polychrom.contactmaps import (
    averageContacts,
    averageContactsSimple,
    binnedContactMap,
    monomerResolutionContactMap,
    monomerResolutionContactMapSubchains,
)
from polychrom.legacy.contactmaps import averageBinnedContactMap as cmapBinnedMap
from polychrom.legacy.contactmaps import averagePureContactMap as cmapPureMap


class DummyContactMap(object):
    "contactmap 'finder' for testing that returns fixed contacts (a) + constant(x)"

    def __init__(self, x, a):
        self.a = a + x
        self.M = 15

    def next(self):
        if self.M == 0:
            raise StopIteration
        self.M -= 1
        return self.a


# setting up seed because we are going to spawn from here -> reimport is going to happen
np.random.seed(42)
ars = [np.random.random((60, 3)) * 4 for _ in range(16)]


def load_function(x):
    return ars[x]


def test_contactmaps():
    """
    This function performs several tests of contactmaps. It uses an artificial class
    above that returns contacts given to it, adding a number given as an "input
    filename".

    It compares contactmaps calculated using different methods, different number of
    processes, and also compares contactmaps calculated using the old legacy
    contactmap finder.

    """

    conts = polymer_analyses.calculate_contacts(ars[0], 1)
    args = np.repeat(np.arange(4, dtype=int), 4)
    cmap1 = averageContacts(DummyContactMap, args, 100, classInitArgs=[conts], nproc=4)
    cmap4 = averageContacts(DummyContactMap, args, 100, classInitArgs=[conts], nproc=1)
    cmap2 = averageContactsSimple(DummyContactMap, args, 100, classInitArgs=[conts])
    # manually creating a contact map
    cmap3 = np.zeros((100, 100))
    for i in args:
        cmap3[conts[:, 0] + i, conts[:, 1] + i] += 15
    cmap3 = cmap3 + cmap3.T

    assert np.allclose(cmap1, cmap2)
    assert np.allclose(cmap1, cmap4)
    assert np.allclose(cmap1, cmap3)

    for n in [1, 4]:
        cmap6 = monomerResolutionContactMap(range(8), cutoff=1, loadFunction=load_function, n=n)
        cmap5 = cmapPureMap(
            range(8),
            cutoff=1,
            loadFunction=load_function,
            n=n,
            printProbability=0.000001,
        )
        print(cmap5.sum(), cmap6.sum())
        assert np.allclose(cmap6, cmap5)

        cmap7 = binnedContactMap(
            range(8),
            chains=[(0, 27), (27, 60)],
            binSize=2,
            cutoff=1,
            loadFunction=load_function,
            n=n,
        )[0]

        cmap8 = cmapBinnedMap(
            range(8),
            chains=[(0, 27), (27, 60)],
            binSize=2,
            cutoff=1,
            loadFunction=load_function,
            n=n,
            printProbability=0.000001,
        )[0]
        assert np.allclose(cmap7, cmap8)


def brute_force_map(confs, cutoff, bins=None, nbins=None):
    "O(N^2) reference: contact (i<j) adds 1 to [bins[i], bins[j]], then map + map.T"
    N = confs[0].shape[0]
    if bins is None:
        bins = np.arange(N)
    if nbins is None:
        nbins = bins.max() + 1
    m = np.zeros((nbins, nbins), dtype=np.int64)
    for c in confs:
        c = np.asarray(c, dtype=np.float64)
        d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
        i, j = np.nonzero(np.triu(d2 <= cutoff * cutoff, 1))
        keep = (bins[i] >= 0) & (bins[j] >= 0)
        np.add.at(m, (bins[i[keep]], bins[j[keep]]), 1)
    return m + m.T


def random_walks(nconf, N, seed=0, step=1.0):
    """
    Random walks with coordinates rounded to 1/64, so that squared distances are exact
    in both float32 and float64, and all the contact finders must agree exactly.
    """
    rng = np.random.default_rng(seed)
    return [np.round(np.cumsum(rng.normal(0, step, (N, 3)), axis=0) * 64) / 64 for _ in range(nconf)]


def test_accumulator_matches_brute_force():
    confs = random_walks(5, 300, step=0.7)
    for cutoff in [0.5, 1.5, 4.0]:
        ref = brute_force_map(confs, cutoff)
        for nthreads in [1, 3, 16]:
            acc = cm.ContactMapAccumulator(300, cutoff, nthreads=nthreads)
            acc.add(np.array(confs[:3]))  # a batch
            acc.add(confs[3])  # single conformations
            acc.add(confs[4])
            res = acc.result()
            assert res.dtype == np.int32
            assert np.array_equal(res, ref)
            assert acc.conformations == 5
    with pytest.raises(RuntimeError):
        acc.add(confs[0])  # no adding after result()


def test_accumulator_bins():
    confs = random_walks(4, 200, seed=1, step=0.6)
    rng = np.random.default_rng(2)
    # non-monotonic bins, with some monomers excluded and the last bins empty
    bins = rng.integers(-1, 17, 200)
    ref = brute_force_map(confs, 1.5, bins=bins, nbins=20)
    acc = cm.ContactMapAccumulator(200, 1.5, bins=bins, nbins=20, nthreads=4)
    acc.add(np.array(confs))
    assert np.array_equal(acc.result(), ref)
    assert ref.sum() > 0


def test_accumulator_geometry_and_dtypes():
    # a stretched chain: the bounding box has far more cells than monomers
    rng = np.random.default_rng(3)
    stretched = np.cumsum(rng.normal(0, 0.3, (500, 3)) + np.array([3.0, 0, 0]), axis=0)
    # all monomers in a plane / on a line / at one point
    flat = rng.random((200, 3)) * [5, 5, 0]
    line = rng.random((200, 3)) * [5, 0, 0] - 1000
    point = np.zeros((50, 3))
    for conf, cutoff in [(stretched, 3.5), (flat, 0.6), (line, 0.1), (point, 1.0)]:
        acc = cm.ContactMapAccumulator(len(conf), cutoff, nthreads=4, dtype=np.float64)
        acc.add(conf)
        assert np.array_equal(acc.result(), brute_force_map([conf], cutoff))

    # arbitrary coordinates: float64 is exact, float32 (default) can differ for pairs right at the cutoff
    rng = np.random.default_rng(4)
    confs = [np.cumsum(rng.normal(0, 0.7, (400, 3)), axis=0) for _ in range(3)]
    ref = brute_force_map(confs, 2.0)
    for dtype in [np.float32, np.float64]:
        for data in [np.array(confs), np.array(confs, dtype=np.float32).astype(np.float64)]:
            acc = cm.ContactMapAccumulator(400, 2.0, dtype=dtype)
            acc.add(data)
            if dtype == np.float64 and data.dtype == np.float64 and np.array_equal(data, np.array(confs)):
                assert np.array_equal(acc.result(), ref)
            else:
                assert np.abs(acc.result() - ref).sum() <= 1e-4 * ref.sum()
    with pytest.raises(ValueError):
        cm.ContactMapAccumulator(400, 2.0, dtype=np.int32)
    # integer input is converted
    acc = cm.ContactMapAccumulator(400, 2.0)
    acc.add(np.round(np.array(confs)).astype(int))
    assert np.array_equal(acc.result(), brute_force_map([np.round(c) for c in confs], 2.0))

    acc = cm.ContactMapAccumulator(400, 2.0)
    bad = confs[0].copy()
    bad[17, 1] = np.nan
    with pytest.raises(RuntimeError):
        acc.add(bad)
    with pytest.raises(ValueError):
        acc.add(confs[0][:100])
    with pytest.raises(ValueError):
        acc.add(confs[0][:, :2])


def test_accumulator_subsample():
    confs = np.array(random_walks(40, 300, seed=5, step=0.5))
    full = cm.ContactMapAccumulator(300, 3.0)
    full.add(confs)
    full = full.result()

    def sub(seed, subsample=0.5):
        acc = cm.ContactMapAccumulator(300, 3.0, seed=seed)
        acc.add(confs[:20], subsample=subsample)
        acc.add(confs[20:], subsample=subsample)
        return acc.result()

    s1 = sub(1)
    assert np.array_equal(s1, sub(1))  # reproducible
    assert not np.array_equal(s1, sub(2))
    assert (s1 <= full).all()  # a subset of the contacts
    assert abs(s1.sum() / full.sum() - 0.25) < 0.02  # fraction^2 of the contacts
    assert np.array_equal(sub(1, subsample=1.0), full)
    assert np.array_equal(sub(1, subsample=lambda cutoff: 1.0), full)
    assert np.array_equal(sub(1, subsample="smart"), full)  # cutoff <= 3: no subsampling
    assert cm.smart_fraction(12) == 0.25
    for wrong in [0, 1.5, "bad"]:
        with pytest.raises(ValueError):
            sub(1, subsample=wrong)


def load_walk(x):
    return walks[x]


def load_walk_or_fail(x):
    if x in (2, 5):
        raise IOError("broken file")
    return walks[x]


def shifted_contacts(data, cutoff):
    "a custom contact finder: must go through the legacy pipeline"
    return polymer_analyses.calculate_contacts(data + 100, cutoff)


walks = random_walks(9, 240, seed=6, step=0.6)


def test_fast_path_matches_legacy():
    files = list(range(9))
    for n in [1, 4, None]:
        fast = monomerResolutionContactMap(files, cutoff=2, loadFunction=load_walk, n=n)
        slow = monomerResolutionContactMap(files, cutoff=2, loadFunction=load_walk, n=n, legacy=True)
        assert np.array_equal(fast, slow)
        assert np.array_equal(fast, brute_force_map(walks, 2))
        custom = monomerResolutionContactMap(
            files, cutoff=2, loadFunction=load_walk, n=n, contactFinder=shifted_contacts
        )
        assert np.array_equal(fast, custom)

        # one chain; several chains; chains that do not cover all the monomers
        for chains in [None, [(0, 100), (100, 240)], [(0, 100), (100, 195)]]:
            kwargs = dict(chains=chains, binSize=7, cutoff=2, loadFunction=load_walk, n=n)
            fast, starts = binnedContactMap(files, **kwargs)
            if chains is None or chains[-1][1] == 240:
                slow, starts2 = binnedContactMap(files, legacy=True, **kwargs)
                assert np.array_equal(fast, slow)
                assert np.array_equal(starts, starts2)
            else:  # the legacy code cannot do this; monomers after the last chain are ignored
                bins = np.r_[np.arange(100) // 7, 15 + np.arange(96) // 7, -np.ones(44, dtype=int)]
                assert np.array_equal(fast, brute_force_map(walks, 2, bins=bins))

        starts = [0, 60, 130]
        fast = monomerResolutionContactMapSubchains(files, starts, 50, cutoff=2, loadFunction=load_walk, n=n)
        slow = monomerResolutionContactMapSubchains(
            files, starts, 50, cutoff=2, loadFunction=load_walk, n=n, legacy=True
        )
        assert np.array_equal(fast, slow)
        assert np.array_equal(fast, brute_force_map([w[s : s + 50] for w in walks for s in starts], 2))

    # files that cannot be loaded are skipped
    fast = monomerResolutionContactMap(
        files, cutoff=2, loadFunction=load_walk_or_fail, exceptionsToIgnore=[IOError], n=4
    )
    assert np.array_equal(fast, brute_force_map([walks[i] for i in files if i not in (2, 5)], 2))
    with pytest.raises(IOError):
        monomerResolutionContactMap(files, cutoff=2, loadFunction=load_walk_or_fail, n=4)


def test_fast_path_subsample():
    files = list(range(9))
    full = monomerResolutionContactMap(files, cutoff=6, loadFunction=load_walk)
    half = monomerResolutionContactMap(files, cutoff=6, loadFunction=load_walk, subsample="smart", seed=0)
    assert np.array_equal(
        half, monomerResolutionContactMap(files, cutoff=6, loadFunction=load_walk, subsample=0.5, seed=0)
    )
    assert (half <= full).all()
    assert abs(half.sum() / full.sum() - 0.25) < 0.05
    # smart_contacts as a contact finder means subsample="smart"
    smart = monomerResolutionContactMap(
        files, cutoff=6, loadFunction=load_walk, contactFinder=polymer_analyses.smart_contacts, seed=0
    )
    assert np.array_equal(smart, half)
    binned = binnedContactMap(files, binSize=10, cutoff=6, loadFunction=load_walk, subsample=0.5, seed=0)[0]
    assert binned.sum() == half.sum()
    with pytest.raises(ValueError):
        monomerResolutionContactMap(files, cutoff=6, loadFunction=load_walk, subsample=0.5, legacy=True)


def test_triag_to_normal():
    for dtype in [np.int32, np.int64, np.float64]:
        for M in [1, 2, 37]:
            triag = np.arange(1, M * (M + 1) // 2 + 1).astype(dtype)
            new = np.zeros((M, M), dtype=dtype)
            new[np.triu_indices(M)] = triag
            res = cm.triagToNormal(triag, M)
            assert res.dtype == dtype
            assert np.array_equal(res, new + new.T)


if __name__ == "__main__":
    test_contactmaps()
