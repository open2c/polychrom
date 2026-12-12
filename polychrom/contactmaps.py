"""
Building contact maps
=====================

This module calculates contact maps, both from polymer simulations and from other
simulations (e.g. 1D simulations of loop extrusion).

Contact maps from conformations
-------------------------------

* :func:`monomerResolutionContactMap`
* :func:`binnedContactMap`
* :func:`monomerResolutionContactMapSubchains`

The first two create a contact map from whole conformations: either monomer-resolution
or binned. The last one creates contact maps from sub-chains, starting at a given set of
starting points; it is useful when a simulation has several copies of a system.

They are built on :class:`ContactMapAccumulator`, which can also be used directly to
accumulate a map from conformations that do not come from a list of files. It runs a
multithreaded C++ kernel: a cell list finds neighbors and adds them directly to the map.
There are no lists of contacts to sort, and threads own disjoint rows of the map, so
there are no locks. Conformations are loaded serially in the main thread.

At a large contact radius (above 8-10) the number of contacts per conformation gets
enormous. Pass ``subsample="smart"`` (or a fraction) to use a random subset of monomers
in each conformation; see :func:`smart_fraction`.

Contact maps from arbitrary contacts (legacy pipeline)
------------------------------------------------------

:func:`averageContacts` accepts a "contact iterator", and can average contacts from
anything that produces them, e.g. positions of loop extruding factors from a 1D loop
extrusion simulation. It is the previous engine of this module: worker processes sort
contacts and add them to shared memory buckets under locks. The functions above fall
back to it for a custom ``contactFinder`` or with ``legacy=True``.

:func:`averageContactsSimple` and :func:`simple_worker` are a one-core reference
implementation of :func:`averageContacts`, which is used when one process is requested.

"""

import ctypes
import multiprocessing as mp
import os
import random
import warnings
from contextlib import closing
from functools import partial

import numpy as np

from . import polymer_analyses, polymerutils

try:
    from . import _contact_kernel
except ImportError:  # extension not built: only the legacy path is available
    _contact_kernel = None


def indexing(smaller, larger, M):
    """converts x-y indexes to index in the upper triangular matrix"""
    return larger + smaller * (M - 1) - smaller * (smaller - 1) // 2


def triagToNormal(triag, M):
    """Convert triangular matrix to a regular matrix"""
    new = np.zeros((M, M), dtype=triag.dtype)
    start = 0
    for i in range(M):  # row i of the upper triangle is a contiguous piece of triag
        new[i, i:] = triag[start : start + M - i]
        start += M - i
    if _contact_kernel is not None and new.dtype == np.int32:
        _contact_kernel.symmetrize(new, min(mp.cpu_count(), 16))  # in place and threaded
        return new
    return new + new.T


def tonumpyarray(mp_arr):
    "Converts mp.array to numpy array"
    return np.frombuffer(mp_arr.get_obj(), dtype=np.int32)  # .reshape((N,N))


def findN(filenames, loadFunction, exceptions):
    "Finds length of data in filenames, handling the fact that files could be not loadable"
    exceptions = tuple(exceptions) if exceptions else ()
    N = -1
    for i in range(30):
        if i == 29:
            raise ValueError("Could not load any of the 30 randomly selected files")
        try:
            N = len(loadFunction(random.choice(filenames)))
            break
        except tuple(exceptions):
            continue
    return N


def init(*args):
    """
    Initializes global arguments for the worker

    """

    global sharedArrays__
    global contactIterator__
    global contactBlock__
    global N__
    global classInitArgs__
    global classInitKwargs__
    global contactProcessing__
    contactProcessing__ = args[-6]
    classInitKwargs__ = args[-4]
    classInitArgs__ = args[-5]
    sharedArrays__ = args[:-6]
    contactIterator__ = args[-3]
    contactBlock__ = args[-2]
    N__ = args[-1]


def chunk(mylist, chunksize):
    """

    Args:
        mylist: array
        chunksize: int

    Returns:
        list of chunks of an array len chunksize (last chunk is less)

    """
    N = len(mylist)
    chunks = list(range(0, N, chunksize)) + [N]
    return [mylist[i:j] for i, j in zip(chunks[:-1], chunks[1:])]


def simple_worker(x, uniqueContacts):
    """
    A "reference" version of "worker" function below that runs on only one core.
    Unlike the actual multicore worker, it can write contacts to the matrix directly
    without sorting. This is useful when your contact finding is faster than sorting
    a 1D array fo contacts

     If uniqueContacts True, assume that contactFinder outputs only unique contacts (
     like pure contact map) if False, do not assume that (like in binned contact
     map). Using False is always safe, but True will add a minor speed up, especially
     for very large contact radius.

    """
    my_iterator = contactIterator__(x, *classInitArgs__, **classInitKwargs__)
    while True:
        try:
            contacts = my_iterator.next()
            if contacts is None:
                continue
            contacts = np.asarray(contacts)
            assert len(contacts.shape) == 2
            if contacts.shape[1] != 2:
                raise ValueError("Contacts.shape[1] must be 2. Exiting.")
            contacts = contactProcessing__(contacts)
            ctrue = indexing(contacts[:, 0], contacts[:, 1], N__)
            if not uniqueContacts:
                position, counts = np.unique(ctrue, return_counts=True)
                sharedArrays__[0][position] += counts
            else:
                sharedArrays__[0][ctrue] += 1
        except StopIteration:
            return


def averageContactsSimple(contactIterator, inValues, N, **kwargs):
    """
    This is a reference one-core implementation

    Args:
        contactIterator:
            an iterator. See descriptions of "filenameContactMap" class below for example and explanations
        inValues:
            an array of values to pass to contactIterator. Would be an array of arrays of filenames etc.
        N:
            Size of the resulting contactmap

        **kwargs:
            arrayDtype: ctypes dtype (default c_int32) for the contact map
            classInitArgs: args to pass to the constructor of contact iterator as second+ args (first is the file list)
            classInitKwargs: dict of keyword args to pass to the coonstructor
            uniqueContacts: whether contact iterator outputs unique contacts (true) or contacts can be duplicate (False)
            contactProcessing: function f(contacts), should return processed contacts

    Returns:
        contactmap

    """
    arrayDtype = kwargs.get("arrayDtype", ctypes.c_int32)
    contactBlock = 0
    classInitArgs = kwargs.get("classInitArgs", [])
    classInitKwargs = kwargs.get("classInitKwargs", {})
    uniqueContacts = kwargs.get("uniqueContacts", False)
    contactProcessing = kwargs.get("contactProcessing", lambda x: x)
    finalSize = N * (N + 1) // 2
    sharedArrays = [np.zeros(finalSize, dtype=arrayDtype)]  # just an array, not a shared array here bc 1 core
    argset = list(sharedArrays) + [
        contactProcessing,
        classInitArgs,
        classInitKwargs,
        contactIterator,
        contactBlock,
        N,
    ]
    init(*argset)
    [simple_worker(x, uniqueContacts) for x in inValues]  # just calling workers
    final = triagToNormal(sharedArrays[0], N)
    return final


def worker(x):
    """This is a parallel implementation of the worker using shared memory buckets
    This worker is being called by the averageContact method
    It receives contacts from the contactIterator by calling .next()
    And puts contacts into the shared memory buckets

    All the locks etc. for shared memory objects are handeled here as well
    """
    import numpy as np

    np.random.seed()
    import random

    random.seed()  # making sure our bucket selectors are really randomized

    sharedNumpy = list(map(tonumpyarray, sharedArrays__))  # shared numpy arrays
    allContacts = []
    contactSum = 0
    myIterator = contactIterator__(x, *classInitArgs__, **classInitKwargs__)  # acquiring and initializing iterator
    stopped = False
    while True:  # main event loop
        try:
            contacts = myIterator.next()  # fetch contacts
            if contacts is None:
                continue
            contacts = np.asarray(contacts)
            assert len(contacts.shape) == 2
            if contacts.shape[1] != 2:
                raise ValueError("Contacts.shape[1] must be 2. Exiting.")
            contactSum += contacts.shape[0]
            allContacts.append(contacts)
        except StopIteration:
            stopped = True

        if (contactSum > contactBlock__) or stopped:  # we aggregated enough contacts.  ready to dump them.
            if len(allContacts) == 0:
                return  # no contacts found at all - exiting (we must be stopped)
            contactSum = 0
            contacts = np.concatenate(allContacts, axis=0)
            contacts = contactProcessing__(contacts)
            if len(contacts) == 0:
                if stopped:  # contactProcessing killed all contacts? are we done?
                    return  # if yes, exiting
                continue  # if not, going to the next bucket
            ctrue = indexing(contacts[:, 0], contacts[:, 1], N__)  # converting to 1D contacts
            position, counts = np.unique(ctrue, return_counts=True)  # unique contacts
            assert position[0] >= 0
            assert position[-1] < N__ * (N__ + 1) // 2  # boundary check for contacts
            chunks = np.array(np.r_[0, np.cumsum(list(map(len, sharedArrays__)))], dtype=int)
            inds = np.searchsorted(position, chunks)  # assinging contacts to chunks here
            if inds[-1] != len(position):
                raise ValueError  # last chunks boundary must be after all contacts)
            indszip = list(zip(inds[:-1], inds[1:]))  # extents of contact buckets

            indarray = list(range(len(sharedArrays__)))
            random.shuffle(indarray)  # shuffled array of contactmap bucket indices we are going to work with
            for j, (st, end) in enumerate(indszip):
                position[st:end] -= chunks[j]  # pre-subtracting offsets now - not to do it when the lock is being held

            while len(indarray) > 0:  # continue until all contacts are put in buckets
                for i in range(len(indarray)):  # going over all buckets
                    ind = indarray[i]  # select current bucket
                    lock = sharedArrays__[ind].get_lock()  # get lock state
                    if i == len(indarray) - 1:  # is this the last bucket?
                        lock.acquire()  # wait for it to be free, and work with it
                    else:
                        if not lock.acquire(0):  # not the last bucket? Try to acquire the lock
                            continue  # if failed, move to the next bucket
                    st, end = indszip[ind]  # succeeded acquiring the lock? Then do things with our bucket
                    sharedNumpy[ind][position[st:end]] += counts[st:end]  # add to the current bucket
                    lock.release()
                    indarray.pop(i)  # remove the index of the bucket because it's finished
                    break  # back to the main loop
            allContacts = []
            if stopped:
                return


def identity(x):
    return x


def averageContacts(contactIterator, inValues, N, **kwargs):
    """
    A main workhorse for averaging contacts on multiple cores into one shared contact
    map. It mostly does managing the arguments, and initializing the variables. All
    of the logic of how contacts are actually put in shared memory buckets is in the
    worker defined above.

    PARAMETERS
    ----------
        contactIterator : iterator
            an iterator. See descriptions of "filenameContactMap" class below for
            example and explanations
        inValues : iterable
            an array of values to pass to contactIterator. Would be an array of arrays
            of filenames or something like that.
        N : int
            Size of one side of the resulting contactmap

        arrayDtype : ctypes dtype (default c_int32) for the contact map
        classInitArgs : args to pass to the constructor of contact iterator
        classInitKwargs: dict of keyword args to pass to the constructor
        contactProcessing: function f(contacts), should return processed contacts
        nproc : int, number of processors(default 4)
        bucketNum: int (default = nproc) Number of memory buckets to use
        contactBlock: int (default 500k) Number of contacts to aggregate before writing

        useFmap : True, False, or callable
            If True, uses mirnylib.systemutils.fmap
            If False, uses multiprocessing.Pool.map
            Otherwise, uses provided function, assuming it of a fork-map type
            (different initializations are needed for forkmap and
            multiprocessing-style map)

            Sorry, no outside multiprocessing-style maps for now, it's easy to fix
            Let me know if it is needed.


    Code that calcualtes a contactmap from a set of polymer conformation is in the
    methods below (averageMonomerResolutionContactMap, etc.)

    An example code that would run a contactmap from a simulation is below:

    ..code-block:: python

        class simContactMap(object):
            "contactmap 'finder' for a simulation"
            def __init__(self, ind):  # accept a parameter (e.g. random number generator seed)
                self.model = initModel(ind)  # pass parameter to the functon that returns me a model object
                self.count = 10000000   # how many times to run a step of the model
                self.model.steps(10000)   # initial steps of the model to equilibrate it

            def next(self):  # actual realization of the self.next method
                if self.count == 0:   # terminate the simulation if we did self.count iterations
                    raise StopIteration
                self.count -= 1      #decrement the counter
                self.model.steps(30)   # advance model by 30 steps
                return np.array(self.model.getSMCs()).T   # return current LEF positions

        mymap = polychrom.contactmaps.averageContacts(simContactMap, range(20), 30000,  nproc=20 )


    """

    arrayDtype = kwargs.get("arrayDtype", ctypes.c_int32)
    nproc = min(kwargs.get("nproc", 4), len(inValues))
    bucketNum = kwargs.get("bucketNum", nproc)
    if nproc == 1:
        return averageContactsSimple(contactIterator, inValues, N, **kwargs)
    contactBlock = kwargs.get("contactBlock", 5000000)
    classInitArgs = kwargs.get("classInitArgs", [])
    classInitKwargs = kwargs.get("classInitKwargs", {})
    contactProcessing = kwargs.get("contactProcessing", identity)
    finalSize = N * (N + 1) // 2
    boundaries = np.linspace(0, finalSize, bucketNum + 1, dtype=int)
    chunks = zip(boundaries[:-1], boundaries[1:])
    sharedArrays = [mp.Array(arrayDtype, int(j - i)) for i, j in chunks]
    argset = list(sharedArrays) + [
        contactProcessing,
        classInitArgs,
        classInitKwargs,
        contactIterator,
        contactBlock,
        N,
    ]

    with closing(mp.Pool(processes=nproc, initializer=init, initargs=argset)) as p:
        p.map(worker, inValues)

    res = np.concatenate([tonumpyarray(i) for i in sharedArrays])
    del sharedArrays  # save memory
    final = triagToNormal(res, N)
    return final


def default_threads():
    """
    Default number of threads for the contact map kernel: 2/3 of the cores available
    to this process. It leaves some room for whatever else is running; the kernel is
    usually limited by loading the conformations anyway.
    """
    try:
        ncores = len(os.sched_getaffinity(0))  # respects taskset / cgroup cpusets
    except AttributeError:  # not on Linux
        ncores = os.cpu_count() or 1
    return max(1, round(ncores * 2 / 3))


def smart_fraction(cutoff, factor=3.0):
    """
    Fraction of monomers to keep when subsampling contacts at a large contact radius:
    ``min(1, factor / cutoff)``.

    The number of contacts grows as cutoff^3, but contacts (i, j) and (i + a, j + b)
    with ``|a| + |b| <~ cutoff`` carry nearly the same information. Keeping a random
    fraction ~1/cutoff of the monomers makes the number of contacts grow only linearly
    with the cutoff. This is the same idea as in
    :func:`polychrom.polymer_analyses.smart_contacts`, which uses ``1 / cutoff``; the
    kernel here is fast enough to afford a 3 times larger fraction (9 times more
    contacts).
    """
    return min(1.0, factor / float(cutoff))


def _resolve_fraction(subsample, cutoff):
    if subsample is None:
        return 1.0
    if isinstance(subsample, str):
        if subsample != "smart":
            raise ValueError("subsample must be None, 'smart', a fraction, or a function of cutoff")
        frac = smart_fraction(cutoff)
    elif callable(subsample):
        frac = float(subsample(cutoff))
    else:
        frac = float(subsample)
    if not 0 < frac <= 1:
        raise ValueError(f"subsampling fraction must be in (0, 1], got {frac}")
    return frac


class ContactMapAccumulator(object):
    """
    Accumulates a contact map from conformations, using all the cores.

    This is the engine behind :func:`monomerResolutionContactMap` and
    :func:`binnedContactMap`. Use it directly when conformations do not come from a
    list of files, e.g. to build a map on the fly:

    .. code-block:: python

        acc = ContactMapAccumulator(N, cutoff=5, nthreads=16)
        for block in trajectory:      # block is N x 3, or B x N x 3
            acc.add(block)
        hmap = acc.result()

    Unlike :func:`averageContacts`, it does not build lists of contacts: a cell list
    finds neighbors and increments the map directly, and threads own disjoint rows of
    the map, so there is nothing to sort and nothing to lock. It is typically 5-15
    times faster, and needs no multiprocessing.

    Parameters
    ----------
    N : int
        Number of monomers in a conformation
    cutoff : float
        Contact radius
    bins : array of N ints, optional
        Row/column of the map for each monomer. Default is monomer resolution
        (``bins = arange(N)``). Monomers with a negative bin are ignored.
    nbins : int, optional
        Size of the map. Default is ``max(bins) + 1``.
    nthreads : int, optional
        Number of threads. Default is 2/3 of the available cores (:func:`default_threads`).
    seed : int or numpy Generator, optional
        Seed for the subsampling of monomers
    dtype : np.float32 (default) or np.float64
        Precision of the distance calculation. Coordinates are converted to it.

    Notes
    -----
    Distances are calculated in float32 by default, which is what simulations save
    and is faster. Compared to a float64 calculation (the legacy code, cKDTree), a pair
    whose distance is within rounding error of the cutoff can be classified
    differently: about 1 pair in 10^7. With dtype=np.float64 the map is identical to
    that of the legacy code.
    """

    def __init__(self, N, cutoff, bins=None, nbins=None, nthreads=None, seed=None, dtype=np.float32):
        if _contact_kernel is None:
            raise ImportError(
                "polychrom._contact_kernel is not built; run `python setup.py build_ext --inplace` "
                "or use averageContacts"
            )
        self.N = int(N)
        self.cutoff = float(cutoff)
        if not self.cutoff > 0:
            raise ValueError("cutoff must be positive")
        self.nthreads = default_threads() if nthreads is None else max(1, int(nthreads))
        self.rng = np.random.default_rng(seed)
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError("dtype must be float32 or float64")

        if bins is None:
            bins = np.arange(self.N, dtype=np.int32)
        bins = np.asarray(bins)
        if bins.shape != (self.N,):
            raise ValueError("bins must have one entry per monomer")
        self._valid = bins >= 0  # monomers that take part in the map
        self._all_valid = bool(self._valid.all())
        self._bins = np.where(self._valid, bins, 0).astype(np.int32)
        self.nbins = int(self._bins.max()) + 1 if self.N > 0 else 0
        if nbins is not None:
            if nbins < self.nbins:
                raise ValueError("nbins is smaller than max(bins) + 1")
            self.nbins = int(nbins)

        # monomers grouped by bin: a thread works on all monomers of one row of the map
        order = np.argsort(self._bins, kind="stable")
        self._row_members = order.astype(np.int64)
        self._row_start = np.searchsorted(self._bins[order], np.arange(self.nbins + 1)).astype(np.int64)

        self._map = np.zeros((self.nbins, self.nbins), dtype=np.int32)
        self._finished = False
        self.conformations = 0

    def add(self, data, subsample=None):
        """
        Adds contacts of one (N x 3) or several (B x N x 3) conformations to the map.

        Parameters
        ----------
        data : N x 3 or B x N x 3 array
            Conformations. Passing several at once is faster than one by one.
        subsample : None, "smart", float, or function of cutoff; optional
            Use only a random fraction of the monomers (drawn independently for each
            conformation), which keeps the fraction^2 of contacts. "smart" uses
            :func:`smart_fraction`. Default is to use all the monomers.
        """
        if self._finished:
            raise RuntimeError("result() was already called; create a new accumulator")
        data = np.asarray(data)
        if data.ndim == 2:
            data = data[None]
        if data.ndim != 3 or data.shape[2] != 3:
            raise ValueError("Incorrect polymer data shape. Must be Nx3 or BxNx3.")
        if data.shape[1] != self.N:
            raise ValueError(f"Expected conformations of {self.N} monomers, got {data.shape[1]}")
        if self.dtype == np.float32:
            func = _contact_kernel.accumulate_float32
        else:
            func = _contact_kernel.accumulate_float64
        data = np.ascontiguousarray(data, dtype=self.dtype)

        frac = _resolve_fraction(subsample, self.cutoff)
        B = data.shape[0]
        if frac < 1:
            mask = self.rng.random((B, self.N), dtype=np.float32) < frac
            if not self._all_valid:
                mask &= self._valid
        else:
            mask = np.broadcast_to(self._valid, (B, self.N))
        mask = np.ascontiguousarray(mask).view(np.uint8)

        ret = func(data, self.cutoff, self._bins, self._row_start, self._row_members, mask, self._map, self.nthreads)
        if ret != 0:
            raise RuntimeError("Data contains NANs")
        self.conformations += B

    def result(self):
        """
        Returns the symmetric contact map (int32). As in the rest of this module, a
        contact (i, j) adds 1 to both [i, j] and [j, i], so contacts within one bin add
        2 to the diagonal. The accumulator cannot be used after this.
        """
        if not self._finished:
            _contact_kernel.symmetrize(self._map, self.nthreads)
            self._finished = True
        return self._map


def _load_conformations(filenames, loadFunction, exceptionsToIgnore):
    "Yields conformations from filenames, skipping the ones that fail with exceptionsToIgnore"
    exceptions = tuple(exceptionsToIgnore) if exceptionsToIgnore else ()
    for filename in filenames:
        try:
            data = loadFunction(filename)
        except exceptions:
            print("contactmap manager could not load file", filename)
            continue
        data = np.asarray(data)
        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError("Incorrect polymer data shape. Must be Nx3.")
        yield data


def _accumulate_conformations(conformations, makeAccumulator, subsample):
    """
    Feeds an iterable of N x 3 conformations to an accumulator in batches.
    makeAccumulator(N) is called once the first conformation is seen.
    """
    acc = None
    batch = []
    batchSize = 1
    for data in conformations:
        if acc is None:
            acc = makeAccumulator(len(data))
            # enough conformations at once to keep all the threads busy, but bounded memory
            batchSize = int(np.clip(8000000 // max(len(data), 1), 8, 64))
        elif len(data) != acc.N:
            raise ValueError(f"Conformations have different lengths: {acc.N} and {len(data)}")
        batch.append(data)
        if len(batch) == batchSize:
            acc.add(np.array(batch), subsample=subsample)
            batch = []
    if acc is None:
        raise ValueError("Could not load any conformations")
    if batch:
        acc.add(np.array(batch), subsample=subsample)
    return acc.result()


def _use_fast_path(contactFinder, subsample, legacy):
    """
    Decides between the new accumulator and the legacy averageContacts pipeline.
    Returns (use fast path, subsample, contact finder).
    """
    if contactFinder is None or contactFinder is polymer_analyses.calculate_contacts:
        standard = True
    elif contactFinder is polymer_analyses.smart_contacts:
        standard = True
        if subsample is None:
            subsample = "smart"
    else:
        standard = False  # custom contact finder: only the legacy path can call it
    fast = standard and not legacy and _contact_kernel is not None
    if not fast:
        if subsample is not None and contactFinder is not polymer_analyses.smart_contacts:
            raise ValueError(
                "subsample is only supported by the fast contact map code; "
                "it cannot be used with legacy=True or a custom contactFinder"
            )
        if contactFinder is None:
            contactFinder = polymer_analyses.calculate_contacts
    return fast, subsample, contactFinder


class filenameContactMap(object):
    """
    This is the iterator for the contact map finder
    """

    def __init__(
        self,
        filenames,
        cutoff=1.7,
        loadFunction=None,
        exceptionsToIgnore=[],
        contactFunction=None,
    ):
        """
        Init accepts arguments to initialize the iterator. filenames will be one of
        the items in the inValues list of the "averageContacts" function cutoff and
        loadFunction should be provided either in classInitArgs or classInitKwargs of
        averageContacts

        When initialized, the iterator should store these args properly and create
        all necessary constructs
        """
        self.filenames = filenames
        self.cutoff = cutoff
        if loadFunction is None:
            loadFunction = polymerutils.load
        if contactFunction is None:
            contactFunction = polymer_analyses.calculate_contacts
        self.exceptionsToIgnore = tuple(exceptionsToIgnore) if exceptionsToIgnore else ()
        self.contactFunction = contactFunction
        self.loadFunction = loadFunction
        self.i = 0

    def next(self):
        """
        This is the method which gets called by the worker asking for contacts. This
        method should return new set of contacts each time it is called When there
        are no more contacts to return (all filenames are gone, or simulation is
        over), then this method should raise StopIteration
        """
        if self.i == len(self.filenames):
            raise StopIteration
        try:
            data = self.loadFunction(self.filenames[self.i])
        except tuple(self.exceptionsToIgnore):
            print("contactmap manager could not load file", self.filenames[self.i])
            self.i += 1
            return None
        contacts = self.contactFunction(data, cutoff=self.cutoff)
        self.i += 1
        return contacts


def monomerResolutionContactMap(
    filenames,
    cutoff=5,
    n=None,  # Num threads
    contactFinder=polymer_analyses.calculate_contacts,
    loadFunction=polymerutils.load,
    exceptionsToIgnore=[],
    useFmap=False,
    subsample=None,
    seed=None,
    legacy=False,
):
    """
    Monomer-resolution contact map averaged over conformations in filenames.

    Parameters
    ----------
    filenames : list
        Things to pass to loadFunction (e.g. URIs from
        :func:`polychrom.hdf5_format.list_URIs`)
    cutoff : float
        Contact radius
    n : int, optional
        Number of threads. Default is 2/3 of the available cores
        (:func:`default_threads`). For the legacy path it is the number of processes,
        8 by default.
    contactFinder : callable, optional
        :func:`polymer_analyses.calculate_contacts` (default) and
        :func:`polymer_analyses.smart_contacts` are handled by the fast
        :class:`ContactMapAccumulator`; the latter is equivalent to
        ``subsample="smart"``. Any other function is called through the legacy
        :func:`averageContacts` pipeline.
    loadFunction : callable
        loadFunction(filename) should return an N x 3 array
    exceptionsToIgnore : list of exceptions
        Files that fail to load with one of these are skipped
    subsample : None, "smart", float, or function of cutoff; optional
        Use a random fraction of monomers in each conformation. Needed at large cutoffs
        (> 8-10), where the number of contacts gets enormous. "smart" uses
        :func:`smart_fraction`, i.e. min(1, 3 / cutoff).
    seed : int, optional
        Seed for subsampling
    legacy : bool
        Force the legacy multiprocessing pipeline

    Returns
    -------
    N x N int32 contact map
    """
    fast, subsample, contactFinder = _use_fast_path(contactFinder, subsample, legacy)
    if n is None:
        n = default_threads() if fast else 8
    if fast:
        return _accumulate_conformations(
            _load_conformations(filenames, loadFunction, exceptionsToIgnore),
            lambda N: ContactMapAccumulator(N, cutoff, nthreads=n, seed=seed),
            subsample,
        )
    N = findN(filenames, loadFunction, exceptionsToIgnore)
    args = [cutoff, loadFunction, exceptionsToIgnore, contactFinder]
    values = [filenames[i::n] for i in range(n)]
    return averageContacts(
        filenameContactMap,
        values,
        N,
        classInitArgs=args,
        useFmap=useFmap,
        uniqueContacts=True,
        nproc=n,
    )


def contactAction(contacts, myBins):
    contacts = np.asarray(contacts, order="C")
    cshape = contacts.shape
    contacts = contacts.reshape(-1)
    contacts = np.searchsorted(myBins[0], contacts) - 1
    contacts = contacts.reshape(cshape)
    return contacts


def binnedContactMap(
    filenames,
    chains=None,
    binSize=5,
    cutoff=5,
    n=None,  # Num threads
    contactFinder=polymer_analyses.calculate_contacts,
    loadFunction=polymerutils.load,
    exceptionsToIgnore=[],
    useFmap=False,
    subsample=None,
    seed=None,
    legacy=False,
):
    """
    Binned contact map averaged over conformations in filenames.

    chains is a list of (start, end) of chains; each chain is binned separately with
    bins of binSize monomers (default is one chain with all the monomers). See
    :func:`monomerResolutionContactMap` for the other arguments.

    Returns
    -------
    (contact map, starts of the chains in the map)
    """
    fast, subsample, contactFinder = _use_fast_path(contactFinder, subsample, legacy)
    if n is None:
        n = default_threads() if fast else 8
    if not fast:
        n = min(n, len(filenames))
    N = findN(filenames, loadFunction, exceptionsToIgnore)

    if chains is None:
        chains = [[0, N]]

    bins = []
    chains = np.asarray(chains)
    chainBinNums = np.ceil((chains[:, 1] - chains[:, 0]) / (0.0 + binSize))

    for i in range(len(chainBinNums)):
        bins.append(binSize * (np.arange(int(chainBinNums[i]))) + chains[i, 0])
    bins.append(np.array([chains[-1, 1] + 1]))
    bins = np.concatenate(bins) - 0.5
    Nbase = len(bins) - 1

    if Nbase > 25000:
        warnings.warn(UserWarning("very large contact map" " may be difficult to visualize"))

    chromosomeStarts = np.cumsum(chainBinNums)
    chromosomeStarts = np.hstack((0, chromosomeStarts))

    if fast:
        # the same monomer -> bin assignment as in contactAction below;
        # monomers outside of all bins (before the first chain or after the last) are ignored
        monomerBins = np.searchsorted(bins, np.arange(N)) - 1
        monomerBins[monomerBins >= Nbase] = -1
        mymap = _accumulate_conformations(
            _load_conformations(filenames, loadFunction, exceptionsToIgnore),
            lambda N: ContactMapAccumulator(N, cutoff, bins=monomerBins, nbins=Nbase, nthreads=n, seed=seed),
            subsample,
        )
        return mymap, chromosomeStarts

    args = [cutoff, loadFunction, exceptionsToIgnore, contactFinder]
    values = [filenames[i::n] for i in range(n)]
    mymap = averageContacts(
        filenameContactMap,
        values,
        Nbase,
        classInitArgs=args,
        useFmap=useFmap,
        contactProcessing=partial(contactAction, myBins=[bins]),
        nproc=n,
    )
    return mymap, chromosomeStarts


class filenameContactMapRepeat(object):
    """
    This is a interator for the repeated contact map finder
    """

    def __init__(
        self,
        filenames,
        mapStarts,
        mapN,
        cutoff=1.7,
        loadFunction=None,
        exceptionsToIgnore=[],
        contactFunction=None,
    ):
        """
        Init accepts arguments to initialize the iterator. filenames will be one of
        the items in the inValues list of the "averageContacts" function cutoff and
        loadFunction should be provided either in classInitArgs or classInitKwargs of
        averageContacts

        When initialized, the iterator should store these args properly and create
        all necessary constructs
        """
        if loadFunction is None:
            loadFunction = polymerutils.load
        if contactFunction is None:
            contactFunction = polymer_analyses.calculate_contacts
        self.filenames = filenames
        self.cutoff = cutoff
        self.exceptionsToIgnore = tuple(exceptionsToIgnore) if exceptionsToIgnore else ()
        self.mapStarts = mapStarts
        self.mapN = mapN
        self.contactFunction = contactFunction
        self.loadFunction = loadFunction

        self.i = 0
        self.curStarts = []

    def next(self):
        """
        This is the method which gets called by the worker asking for contacts. This
        method should return new set of contacts each time it is called When there
        are no more contacts to return (all filenames are gone, or simulation is
        over), then this method should raise StopIteration
        """

        try:
            if len(self.curStarts) == 0:
                if self.i == len(self.filenames):
                    raise StopIteration
                self.data = self.loadFunction(self.filenames[self.i])
                self.curStarts = list(self.mapStarts)
                self.i += 1
            start = self.curStarts.pop()
            data = self.data[start : start + self.mapN]
            assert len(data) == self.mapN
        except tuple(self.exceptionsToIgnore):
            print("contactmap manager could not load file", self.filenames[self.i])
            self.i += 1
            return None
        contacts = self.contactFunction(data, cutoff=self.cutoff)
        return contacts


def monomerResolutionContactMapSubchains(
    filenames,
    mapStarts,
    mapN,
    cutoff=5,
    n=None,  # Num threads
    method=polymer_analyses.calculate_contacts,
    loadFunction=polymerutils.load,
    exceptionsToIgnore=[],
    useFmap=False,
    subsample=None,
    seed=None,
    legacy=False,
):
    """
    Monomer-resolution contact map averaged over sub-chains of mapN monomers that start
    at mapStarts in each conformation (e.g. several copies of a system in one
    simulation). Only contacts within a sub-chain are counted. `method` is the contact
    finder; see :func:`monomerResolutionContactMap` for the other arguments.
    """
    fast, subsample, method = _use_fast_path(method, subsample, legacy)
    if n is None:
        n = default_threads() if fast else 8
    if fast:

        def subchains():
            for data in _load_conformations(filenames, loadFunction, exceptionsToIgnore):
                for start in mapStarts:
                    sub = data[start : start + mapN]
                    if len(sub) != mapN:
                        raise ValueError(f"Sub-chain at {start} is shorter than mapN={mapN}")
                    yield sub

        return _accumulate_conformations(
            subchains(), lambda N: ContactMapAccumulator(N, cutoff, nthreads=n, seed=seed), subsample
        )
    args = [mapStarts, mapN, cutoff, loadFunction, exceptionsToIgnore, method]
    values = [filenames[i::n] for i in range(n)]
    return averageContacts(
        filenameContactMapRepeat,
        values,
        mapN,
        classInitArgs=args,
        useFmap=useFmap,
        uniqueContacts=True,
        nproc=n,
    )
