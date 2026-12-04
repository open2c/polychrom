"""
New-style HDF5 trajectories
===========================


The purpose of the HDF5 reporter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are several reasons for migrating to the new HDF5 storage format:

* Saving each conformation as individual file is producing too many files
* Using pickle-based approaches (joblib) makes format python-specific and not backwards compatible; text is clumsy
* Would be nice to save metadata, such as starting conformation, forces, or initial parameters.
* Compression can be benefitial for rounded conformations: can reduce file size by up to 40%

one file vs  many files  vs  several files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Saving each conformation as an individual file is undesirable because it will produce too many files: filesystem
check or backup on 30,000,000 files takes hours/days.

Saving all trajectory as a single files is undesirable because 1. backup software will back up a new copy of the file
every day as it grows; and 2. if the last write fails, the file will end up in the corrupted state and would need to
be recovered.

Solution is: save groups of conformations as individual files. E.g. save conformations 1-50 as one file,
conformations 51-100 as a second file etc.

This way, we are not risking to lose anything if the power goes out at the end. This way, we are not screwing with
backup solutions. This way, we have partial trajectories that can be analyzed. Although partial trajectories are not
realtime, @golobor was proposing a solution to it for debug/development.


Polychrom storage format
^^^^^^^^^^^^^^^^^^^^^^^^

We chose the HDF5-based storage that roughly mimics the MDTraj HDF5 format. It does not have MDTraj topology because
it seemed a little too complicated. However, full MDTraj compatibility may be added in the future


Separation of simulation and repoter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Polychrom separates two entities: a simulation object and a reporter. When a simulation object is initialized,
a reporter (actually, a list of reporters in case you want to use several) is passed to the simulation object.
Simulation object would attempt to save several things: __init__ arguments, starting conformation,
energy minimization results, serialized forces, and blocks of conformations together with time, Ek, Ep.

Each time a simulation object wants to save something, it calls reporter.report(...) for each of the reporters. It
passes a string indicating what is being reported, and a dictionary to save. Reporter will have to interpret this and
save the data. Reporter is also keeping appropriate counts. Users can pass a dict with extra variables to
:py:func:`polychrom.simulation.Simulation.do_block` as ``save_extras`` paramater. This dict will be saved by the
reporter.

.. note::
    Generic Python objects are not supported by HDF5 reporter. Data has to be HDF5-compatible, meaning an array
    of numbers/strings, or a number/string.

The HDF5 reporter used here saves everything into an HDF5 file. For anything except the conformations,
it would immmediately save the data into a single HDF5 file: numpy array compatible structures would be saved as
datasets, and regular types (strings, numbers) would be saved as attributes. For conformations, it would wait until a
certain number of conformations is received. It will then save them all at once into an HDF5 file under groups /1,
/2, /3... /50 for blocks 1,2,3...50 respectively, and save them to `blocks_1-50.h5` file


Multi-stage simulations or loop extrusion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

We frequently have simulations in which a simulation object changes. One example would be changing forces or
parameters throughout the simulation. Another example would be loop extrusion simulations.

In this design, a reporter object can be reused and passed to a new simulation. This would keep counter of
conformations, and also save applied forces etc. again. The reporter would create a file "applied_forces_0.h5" the
first time it receives forces, and "applied_forces_1.h5" the second time it receives forces from a simulation.
Setting `reporter.blocks_only=True` would stop the reporter from saving anything but blocks, which may be helpful for
making loop extrusion conformations. This is currently implemented in the examples


URIs to identify individual conformations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because we're saving several conformations into one file, we designed an URI format to quickly fetch a conformation
by a unique identifyer.

URIs are like that: `/path/to/the/trajectory/blocks_1-50.h5::42`

This URI will fetch block #42 from a file blocks_1-50.h5, which contains blocks 1 through 50 including 1 and 50
:py:func:`polychrom.polymerutils.load` function is compatible with URIs Also, to make it easy to load both old-style
filenames and new-style URIs, there is a function :py:func:`polychrom.polymerutils.fetch_block`. fetch_block will
autodetermine the type of a trajectory folder. So it will fetch both `/path/to/the/trajectory/block42.dat` and
`/path/to/the/trajectory/blocks_x-y.h5::42` automatically


Compressed storage of conformations ("chain_delta_v1")
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If a record contains both ``pos`` (an (N, 3) array) and ``pos_precision`` (a positive number), ``pos`` is
stored in a compact encoding instead of a plain float32 dataset. :py:class:`polychrom.simulation.Simulation`
adds ``pos_precision`` automatically (its ``save_precision`` argument, 1/25 by default).

1. Every coordinate is snapped to an integer grid with step ``pos_precision``. This is the only lossy step:
   the maximum error is ``pos_precision / 2`` for every monomer.
2. Differences between consecutive monomers are taken on the integer grid and stored as int8
   (dataset ``pos_delta``, shape (3, N): x-row, y-row, z-row, one compressed chunk). Because these are exact
   integer differences, the error does **not** accumulate along the chain. If more than 5% of the
   differences do not fit into int8 (bonds much longer than 127 grid steps, e.g. phantom chains with
   long bonds), the conformation is stored as int16 instead; readers do not need to know which was used.
3. Monomer 0 and any monomer whose difference does not fit (chain breaks, very stretched bonds)
   are "anchors": their exact grid coordinates are stored in ``pos_anchor_idx`` (int32, K) and
   ``pos_anchor_pos`` (int32, (K, 3)). Anchors are stored uncompressed (16 bytes each), so they are
   meant to be rare.

For a typical bond length of 1, this takes about 6-8 bits per coordinate, i.e. 2.5-3.5 times less than
float32 rounded to 2 decimals. Loading functions in this module (:py:func:`load_URI`,
:py:func:`load_hdf5_file`) decode it transparently and return ``pos`` as float32, plus ``pos_precision``.
Files without the encoding are read as before.

Files are written with ``libver="v110"``, which reduces HDF5 metadata overhead
(~4 KB -> ~0.8 KB per conformation) and requires HDF5 >= 1.10 to read.


Thinning existing trajectories
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:py:func:`thin_trajectory` shrinks a saved trajectory: it keeps every n-th block (and the last one) and
re-saves positions with the encoding above. Kept blocks keep their original numbers, so a thinned file
``blocks_0-990.h5`` holds blocks 0, 10, ..., 990. :py:func:`list_URIs` lists the blocks actually present in
each file, so thinned folders are read like any other. Code that selects blocks by position in the list
(e.g. ``list_URIs(folder)[1500:]`` to skip equilibration) should select by block number instead.
For example, keeping every 10th block at ``pos_precision=0.1`` reduced a set of loop extrusion
trajectories ~40 times, and changed contact maps (cutoff 7.5) by ~0.02% beyond the effect of using fewer
conformations.

"""

import glob
import json
import os
import shutil
import time
import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, overload

import h5py
import numpy as np

from polychrom import __version__

DEFAULT_OPTS: Dict[str, Union[int, str]] = {"compression_opts": 5, "compression": "gzip"}


POS_ENCODING = "chain_delta_v1"
_INT8_MAX = 127
_INT16_MAX = 32767
MAX_ANCHOR_FRACTION = 0.05  # warn if more than this fraction of monomers have to be stored as anchors
MIN_BOND_STEPS = 5  # warn if the 10th percentile of bond length is below this many grid steps


def encode_positions(pos: np.ndarray, precision: float) -> Dict[str, np.ndarray]:
    """
    Encodes an (N, 3) array of coordinates with the "chain_delta_v1" encoding (see module docs).

    Parameters
    ----------
    pos : np.ndarray
        (N, D) array of coordinates (D is normally 3)
    precision : float
        Grid step. Maximum error of every coordinate after decoding is precision / 2.

    Returns
    -------
    Dict[str, np.ndarray]
        ``pos_delta`` (int8 or int16, (D, N)), ``pos_anchor_idx`` (int32, K), ``pos_anchor_pos`` (int32, (K, D))
    """
    pos = np.asarray(pos, dtype=np.float64)
    if not np.isfinite(precision) or not precision > 0:
        raise ValueError(f"pos_precision must be a finite positive number, got {precision}")
    if pos.ndim != 2:
        raise ValueError(f"pos must be an (N, 3) array to use pos_precision, got shape {pos.shape}")
    if not np.isfinite(pos).all():
        raise ValueError("pos contains non-finite values")
    q = np.round(pos / precision)
    if len(q) and np.abs(q).max() >= 2**31:
        raise ValueError(f"Coordinates too large for an int32 grid with pos_precision={precision}")
    q = q.astype(np.int64)
    d = np.diff(q, axis=0, prepend=np.zeros((1, q.shape[1]), np.int64))
    step = np.abs(d).max(axis=1, initial=0)
    if len(step):
        step[0] = 0  # monomer 0 is always an anchor; its "difference" is the absolute position
    # int8 unless too many bonds do not fit (long bonds relative to precision): then int16
    limit, dtype = _INT8_MAX, np.int8
    if len(step) and (step > _INT8_MAX).mean() > MAX_ANCHOR_FRACTION:
        limit, dtype = _INT16_MAX, np.int16
    is_anchor = step > limit
    if len(is_anchor):
        is_anchor[0] = True
    _check_precision(d, is_anchor, precision, limit)
    anchor_idx = np.flatnonzero(is_anchor)
    anchor_pos = q[anchor_idx]
    d[anchor_idx] = 0
    return {
        "pos_delta": np.ascontiguousarray(d.T.astype(dtype)),
        "pos_anchor_idx": anchor_idx.astype(np.int32),
        "pos_anchor_pos": anchor_pos.astype(np.int32),
    }


def decode_positions(
    pos_delta: np.ndarray, pos_anchor_idx: np.ndarray, pos_anchor_pos: np.ndarray, precision: float
) -> np.ndarray:
    """Inverse of :py:func:`encode_positions`. Returns an (N, D) float32 array."""
    d = np.asarray(pos_delta).T.astype(np.int64)
    c = np.cumsum(d, axis=0)  # running sum; anchors contribute 0 here
    anchor_idx = np.asarray(pos_anchor_idx, dtype=np.int64).ravel()
    if len(d) and (len(anchor_idx) == 0 or anchor_idx[0] != 0):
        raise ValueError("Corrupted chain_delta encoding: monomer 0 must be an anchor")
    offset = np.asarray(pos_anchor_pos, dtype=np.int64).reshape(len(anchor_idx), d.shape[1]) - c[anchor_idx]
    seglen = np.diff(np.append(anchor_idx, len(d)))
    q = c + np.repeat(offset, seglen, axis=0)
    return (q * float(precision)).astype(np.float32)


def _check_precision(d: np.ndarray, is_anchor: np.ndarray, precision: float, limit: int = _INT8_MAX) -> None:
    """Cheap checks that precision suits the data. d: (N, 3) grid differences (d[0] is absolute)."""
    if len(d) < 20:
        return
    frac = is_anchor.mean()
    if frac > MAX_ANCHOR_FRACTION:
        warnings.warn(
            f"{frac:.1%} of monomers have a bond component longer than {limit} grid steps "
            f"({limit * precision:.3g} distance units) and were stored as anchors. "
            f"Storage will be inefficient; consider a coarser pos_precision than {precision}.",
            stacklevel=4,
        )
    bond = np.sqrt((d[1:].astype(np.float64) ** 2).sum(axis=1))
    p10 = np.percentile(bond, 10)
    if p10 < MIN_BOND_STEPS:
        warnings.warn(
            f"10% of bonds are shorter than {p10:.1f} grid steps ({p10 * precision:.3g} distance units) "
            f"at pos_precision={precision}: rounding error (up to {precision / 2:.3g} per coordinate) "
            f"is large relative to bond length. Consider a finer pos_precision.",
            stacklevel=4,
        )


def _read_h5_group(gr: h5py.Group) -> Dict[str, Any]:
    """
    Reads all attributes of an HDF5 group, and returns a dict of them

    Parameters
    ----------
    gr : h5py.Group
        HDF5 group to read from

    Returns
    -------
    Dict[str, Any]
        Dictionary containing all datasets and attributes from the group
    """
    result = {i: j[:] for i, j in gr.items()}
    if "pos_delta" in result:
        encoding = gr.attrs.get("pos_encoding", b"")
        if isinstance(encoding, bytes):
            encoding = encoding.decode()
        if encoding != POS_ENCODING:
            raise ValueError(f"Unknown pos_encoding {encoding!r}; a newer version of polychrom may be needed")
        result["pos"] = decode_positions(
            result.pop("pos_delta"),
            result.pop("pos_anchor_idx"),
            result.pop("pos_anchor_pos"),
            gr.attrs["pos_precision"],
        )
    for i, j in gr.attrs.items():
        if i == "pos_encoding":
            continue
        # Convert bytes to string if it's a bytes string
        if isinstance(j, bytes):
            try:
                result[i] = j.decode("utf-8")
            except UnicodeDecodeError:
                result[i] = j
        else:
            result[i] = j
    return result


def _convert_to_hdf5_array(data: Any) -> Tuple[Optional[str], Optional[Union[np.ndarray, Any]]]:
    """
    Attempts to convert data to HDF5 compatible array
    or to an HDF5 attribute compatible entity (str, number)

    Does its best at determining if this is a "normal"
    object (str, int, float), or an array.

    Right now, if something got converted to a numpy object dtype,
    it is discarded and not saved in any way.
    We could think about pickling those cases, or JSONing them...

    Parameters
    ----------
    data : Any
        Data to convert to HDF5-compatible format

    Returns
    -------
    Tuple[Optional[str], Optional[Union[np.ndarray, Any]]]
        Tuple of (datatype, converted_data) where datatype is "item", "ndarray", or None
    """
    if isinstance(data, str):
        data = np.array(data, dtype="S")
    data = np.array(data)

    if data.dtype == np.dtype("O"):
        return None, None

    if len(data.shape) == 0:
        return "item", data.item()
    else:
        return "ndarray", data


def _write_group(dataDict: Dict[str, Any], group: h5py.Group, dset_opts: Optional[Dict[str, Any]] = None) -> None:
    """
    Writes a dictionary of elements to an HDF5 group
    Puts all "items" into attrs, and all ndarrays into datasets

    Parameters
    ----------
    dataDict : Dict[str, Any]
        Dictionary of data to write
    group : h5py.Group
        HDF5 group to write to
    dset_opts : Optional[Dict[str, Any]]
        Dictionary of arguments passed to create_dataset function
        (compression would be here for example). By default set to DEFAULT_OPTS
    """
    if dset_opts is None:
        dset_opts = DEFAULT_OPTS
    precision = dataDict.get("pos_precision", False)
    if "pos" in dataDict and precision:
        dataDict = dict(dataDict)  # do not modify the caller's dict
        encoded = encode_positions(dataDict.pop("pos"), precision)
        delta = encoded.pop("pos_delta")
        opts = {**dset_opts, "chunks": delta.shape} if delta.size else {}
        if delta.size and delta.dtype.itemsize > 1:
            opts["shuffle"] = True  # high bytes of int16 differences are nearly constant
        group.create_dataset("pos_delta", data=delta, **opts)
        for name, data in encoded.items():
            group.create_dataset(name, data=data)
        group.attrs["pos_encoding"] = POS_ENCODING
    for name, data in dataDict.items():
        datatype, converted = _convert_to_hdf5_array(data)
        if datatype is None:
            warnings.warn(f"Could not convert record {name} of type {type(data)}")
        elif datatype == "item":
            # The numpy conversion is only a type probe. Strings must be
            # written as the original Python str so h5py stores them as
            # variable-length UTF-8: the fixed-length "S" bytes form hits
            # HDF5's 64KB object-header limit for attributes on older HDF5
            # runtimes (e.g. applied_forces XML of a large system).
            group.attrs[name] = data if isinstance(data, str) else converted
        elif datatype == "ndarray":
            # Unicode arrays have no direct HDF5 mapping (h5py raises
            # "No conversion path for dtype('<U*')") — pass the original
            # data so lists of strings are stored as variable-length strings.
            if converted.dtype.kind == "U":
                group.create_dataset(name, data=data, **dset_opts)
            else:
                group.create_dataset(name, data=converted, **dset_opts)
        else:
            raise ValueError(f"Unknown datatype: {datatype}")


@overload
def list_URIs(  # type: ignore[overload-overlap]
    folder: str, empty_error: bool = ..., read_error: bool = ..., return_dict: Literal[False] = ...
) -> List[str]: ...


@overload
def list_URIs(
    folder: str, empty_error: bool = ..., read_error: bool = ..., return_dict: Literal[True] = ...
) -> Dict[int, str]: ...


@overload  # dummy overload
def list_URIs(
    folder: str, empty_error: bool = ..., read_error: bool = ..., return_dict: bool = ...
) -> Union[List[str], Dict[int, str]]: ...


def list_URIs(
    folder: str, empty_error: bool = True, read_error: bool = True, return_dict: bool = False
) -> Union[List[str], Dict[int, str]]:
    """
    Makes a list of URIs (path-like records for each block). for a trajectory folder
    Now we store multiple blocks per file, and URI is a
    Universal Resource Identifier for a block.

    It is be compatible with polymerutils.load, and with contactmap finders, and is
    generally treated like a filename.

    This function checks that the HDF5 file is openable (if read_error==True),
    and lists the blocks (groups) that are actually present in each file, so files that do not hold
    every block of their filename range (e.g. thinned with :py:func:`thin_trajectory`) are listed
    correctly. It does not check that the data inside each block is readable.
    If read_error==False, a non-openable file is fully ignored.
    NOTE: This covers the most typical case of corruption due to a terminated write,
    because an HDF5 file becomes invalid in that case.

    It does not check continuity of blocks (blocks_1-10.h5; blocks_20-30.h5 is valid)
    But it does error if one block is listed twice
    (e.g. blocks_1-10.h5; blocks_5-15.h5 is invalid)

    Parameters
    ----------

    folder : str
        folder to find conformations in
    empty_error : bool, optional
        Raise error if the folder does not exist or has no files, default True
    read_error : bool, optional
        Raise error if one of the HDF5 files cannot be read, default True
    return_dict : bool, optional
        True: return a dict of {block_number, URI}.
        False: return a list of URIs. This is a default.

    """

    files = glob.glob(os.path.join(folder, "blocks_*-*.h5"))
    if len(files) == 0:
        if empty_error:
            raise ValueError(f"No files found in folder {folder}")
    filenames = {}
    for file in files:
        try:
            with h5py.File(file, "r") as f:
                keys = list(f.keys())
        except Exception:
            if read_error:
                raise ValueError(f"Cannot read file {file}")
            warnings.warn(
                f"Skipping unreadable file {file}: its blocks will be missing from the returned URIs",
                RuntimeWarning,
            )
            continue
        for i in sorted(int(k) for k in keys):
            if i in filenames:
                raise ValueError(f"Block {i} exists more than once")
            filenames[i] = file + f"::{i}"
    if not return_dict:
        return [i[1] for i in sorted(filenames.items(), key=lambda x: int(x[0]))]
    else:
        return {int(i[0]): i[1] for i in sorted(filenames.items(), key=lambda x: int(x[0]))}


def load_URI(dset_path: str) -> Dict[str, Any]:
    """
    Loads a single block of the simulation using address provided by list_URIs

    Parameters
    ----------
    dset_path : str
        Path in format: /path/to/trajectory/folder/blocks_X-Y.h5::Z
        where Z is the block number

    Returns
    -------
    Dict[str, Any]
        Dictionary containing the block data
    """
    if "::" not in dset_path:
        raise ValueError(f"Invalid URI format: {dset_path}. Expected format: filename.h5::block_number")

    fname, group = dset_path.split("::")
    with h5py.File(fname, mode="r") as myfile:
        return _read_h5_group(myfile[group])  # type: ignore


def save_hdf5_file(
    filename: str, data_dict: Dict[str, Any], dset_opts: Optional[Dict[str, Any]] = None, mode: str = "w"
) -> None:
    """
    Saves data_dict to filename

    Parameters
    ----------
    filename : str
        Path to the HDF5 file to save
    data_dict : Dict[str, Any]
        Dictionary of data to save
    dset_opts : Optional[Dict[str, Any]]
        Options for dataset creation (e.g., compression)
    mode : str
        File opening mode (default "w")
    """
    if dset_opts is None:
        dset_opts = DEFAULT_OPTS
    with h5py.File(filename, mode=mode, libver="v110") as file:
        _write_group(data_dict, file, dset_opts=dset_opts)


def load_hdf5_file(fname: str) -> Dict[str, Any]:
    """
    Loads a saved HDF5 file, reading all datasets and attributes.
    We save arrays as datasets, and regular types as attributes in HDF5

    Parameters
    ----------
    fname : str
        Path to the HDF5 file to load

    Returns
    -------
    Dict[str, Any]
        Dictionary containing all data from the file
    """
    with h5py.File(fname, mode="r") as myfile:
        return _read_h5_group(myfile)


THINNED_MARKER = "THINNED.json"
_THIN_TMP = ".thin_tmp"


def _finish_thinning(folder: str, info: Dict[str, Any]) -> None:
    """Last step of in-place thinning: replace old block files with the new ones. Idempotent."""
    tmp = os.path.join(folder, _THIN_TMP)
    for f in info["old_files"]:
        path = os.path.join(folder, f)
        if f not in info["new_files"] and os.path.exists(path):
            os.remove(path)
    for f in info["new_files"]:
        if os.path.exists(os.path.join(tmp, f)):
            os.replace(os.path.join(tmp, f), os.path.join(folder, f))
    missing = [f for f in info["new_files"] if not os.path.exists(os.path.join(folder, f))]
    if missing:
        raise RuntimeError(f"Thinned files missing from {folder}: {missing}")
    with open(os.path.join(folder, THINNED_MARKER), "w") as fh:
        json.dump(info, fh, indent=1)
    os.remove(os.path.join(tmp, "READY"))
    os.rmdir(tmp)


def _verify_thinned(filename: str, datas: Dict[int, Dict[str, Any]], pos_precision: Optional[float]) -> None:
    """Checks that a written file holds exactly the given blocks, with pos within the rounding error."""
    with h5py.File(filename, "r") as f:
        if sorted(int(i) for i in f.keys()) != sorted(datas):
            raise RuntimeError(f"{filename}: block set differs from what was written")
        for block, old in datas.items():
            new = _read_h5_group(f[str(block)])  # type: ignore
            for name, value in old.items():
                if name == "pos_precision":
                    continue
                if name not in new:
                    raise RuntimeError(f"{filename}::{block}: record {name} is missing")
                if name == "pos":
                    oldpos = np.asarray(value, dtype=np.float64)
                    err = np.abs(np.asarray(new["pos"], dtype=np.float64) - oldpos).max(initial=0)
                    scale = np.abs(oldpos).max(initial=1)
                    tol = (pos_precision / 2 if pos_precision else 0) + 4 * np.finfo(np.float32).eps * scale
                    if not err <= tol:
                        raise RuntimeError(f"{filename}::{block}: position error {err} exceeds {tol}")
                elif not np.array_equal(np.asarray(new[name]), np.asarray(value)):
                    raise RuntimeError(f"{filename}::{block}: record {name} differs")


def thin_trajectory(
    folder: str,
    out_folder: Optional[str] = None,
    stride: int = 10,
    keep_last: bool = True,
    pos_precision: Optional[float] = 0.1,
    blocks_per_file: int = 100,
    dset_opts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Thins a trajectory to save space: keeps every ``stride``-th block (and the last block), and re-saves
    positions with the "chain_delta_v1" encoding at ``pos_precision``.

    Kept blocks keep their original block numbers, so URIs stay meaningful
    (e.g. ``blocks_0-990.h5::990`` is still block 990). Kept blocks are grouped into files of
    ``blocks_per_file`` blocks, named after the first and last block they contain.
    Only the kept blocks are read from the original files.

    Every written file is read back and compared with the original blocks (same blocks, positions within
    ``pos_precision / 2``, all other records identical) before anything is deleted or moved.
    A ``THINNED.json`` file describing what was done is written to the output folder. If it is already
    there, nothing is done and its contents are returned, so this function can be run repeatedly
    over many folders.

    Only ``blocks_*.h5`` files are written. Other files of a trajectory (``initArgs_0.h5``,
    ``applied_forces_0.h5``...) are left where they are, and are not copied to ``out_folder``.

    Parameters
    ----------
    folder : str
        Trajectory folder to thin
    out_folder : str or None, optional
        Folder to write the thinned blocks to; it must not contain block files already.
        None (default) thins ``folder`` in place: new files are written and verified in
        ``folder/.thin_tmp/``, then the original block files are deleted and the new ones moved in.
        If this is interrupted after verification, the next call finishes it; if it is interrupted
        before, the next call starts over.
    stride : int, optional
        Keep blocks whose block number is divisible by ``stride`` (default 10)
    keep_last : bool, optional
        Also keep the last block of the trajectory (default True)
    pos_precision : float or None, optional
        Grid step for storing positions (default 0.1; maximum error is half of it, see
        "Compressed storage of conformations" above). 0.1 is enough for contact maps with typical
        cutoffs; choose a smaller value if you need finer geometry. None keeps positions as they are stored.
    blocks_per_file : int, optional
        Number of kept blocks per output file (default 100); files cover ``stride * blocks_per_file``
        original block numbers each
    dset_opts : dict or None, optional
        Options for dataset creation, by default DEFAULT_OPTS

    Returns
    -------
    Dict[str, Any]
        What was done (the contents of THINNED.json): numbers of blocks, file names, sizes, parameters
    """
    if stride < 1 or blocks_per_file < 1:
        raise ValueError("stride and blocks_per_file must be positive")
    in_place = out_folder is None or os.path.abspath(out_folder) == os.path.abspath(folder)
    dest = folder if in_place else str(out_folder)
    tmp = os.path.join(dest, _THIN_TMP)

    if os.path.exists(os.path.join(dest, THINNED_MARKER)):
        with open(os.path.join(dest, THINNED_MARKER)) as fh:
            return json.load(fh)
    if in_place and os.path.exists(os.path.join(tmp, "READY")):
        with open(os.path.join(tmp, "READY")) as fh:
            info = json.load(fh)
        _finish_thinning(folder, info)
        return info
    if not in_place:
        os.makedirs(dest, exist_ok=True)
        if glob.glob(os.path.join(dest, "blocks_*-*.h5")):
            raise RuntimeError(f"Output folder {dest} already contains block files")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)  # an interrupted attempt that did not finish writing
    os.makedirs(tmp)

    uris = list_URIs(folder, return_dict=True)
    kept = [i for i in uris if i % stride == 0]
    last = max(uris)
    if keep_last and last not in kept:
        kept.append(last)
    groups: Dict[int, List[int]] = {}
    for i in kept:
        groups.setdefault(i // (stride * blocks_per_file), []).append(i)

    new_files = []
    for group in groups.values():
        datas = {}
        for i in group:
            data = load_URI(uris[i])
            if pos_precision is not None and "pos" in data:
                data["pos_precision"] = pos_precision
            datas[i] = data
        filename = f"blocks_{min(group)}-{max(group)}.h5"
        with h5py.File(os.path.join(tmp, filename), mode="w", libver="v110") as file:
            for i, data in datas.items():
                _write_group(data, file.create_group(str(i)), dset_opts=dset_opts)
        _verify_thinned(os.path.join(tmp, filename), datas, pos_precision)
        new_files.append(filename)

    old_files = sorted({os.path.basename(uri.split("::")[0]) for uri in uris.values()})
    info: Dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "polychrom_version": __version__,
        "stride": stride,
        "kept_last_block": keep_last,
        "pos_precision": pos_precision,
        "pos_encoding": POS_ENCODING if pos_precision is not None else None,
        "orig_blocks": len(uris),
        "kept_blocks": len(kept),
        "orig_bytes": sum(os.path.getsize(os.path.join(folder, f)) for f in old_files),
        "new_bytes": sum(os.path.getsize(os.path.join(tmp, f)) for f in new_files),
        "source_folder": os.path.abspath(folder),
        "old_files": old_files,
        "new_files": new_files,
    }
    if in_place:
        with open(os.path.join(tmp, "READY"), "w") as fh:
            json.dump(info, fh)
        _finish_thinning(folder, info)
    else:
        for f in new_files:
            os.replace(os.path.join(tmp, f), os.path.join(dest, f))
        with open(os.path.join(dest, THINNED_MARKER), "w") as fh:
            json.dump(info, fh, indent=1)
        os.rmdir(tmp)
    return info


class HDF5Reporter:
    def __init__(
        self,
        folder: str,
        max_data_length: int = 50,
        h5py_dset_opts: Optional[Dict[str, Any]] = None,
        overwrite: bool = False,
        blocks_only: bool = False,
        check_exists: bool = True,
    ):
        """
        Creates a reporter object that saves a trajectory to a folder

        Parameters
        ----------

        folder : str
            Folder to save data to.

        max_data_length: int, optional (default=50)
            Will save data in groups of max_data_length blocks

        overwrite: bool, optional (default=False)
            Overwrite an existing trajectory in a folder.

        check_exists: bool (optional, default=True)
            Raise an error if previous trajectory exists in the folder

        blocks_only: bool, optional (default=False)
            Only save blocks, do not save any other information



        """

        if h5py_dset_opts is None:
            h5py_dset_opts = DEFAULT_OPTS
        self.prefixes: List[str] = [
            "blocks",
            "applied_forces",
            "initArgs",
            "starting_conformation",
            "energy_minimization",
            "forcekit_polymer_chains",
        ]  # these are used for inferring if a file belongs to a trajectory or not
        self.counter: Dict[str, int] = {}  # initializing all the options and dictionaries
        self.datas: Dict[int, Dict[str, Any]] = {}
        self.max_data_length: int = max_data_length
        self.h5py_dset_opts: Dict[str, Any] = h5py_dset_opts
        self.folder: str = folder
        self.blocks_only: bool = blocks_only

        if not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)

        if overwrite:
            for the_file in os.listdir(folder):
                file_path = os.path.join(folder, the_file)
                if os.path.isfile(file_path):
                    for prefix in self.prefixes:
                        if the_file.startswith(prefix):
                            os.remove(file_path)
                else:
                    raise IOError(
                        f"Subfolder {file_path} in traj folder; not deleting. "
                        "Ensure folder is correct and delete manually."
                    )

        if check_exists:
            if len(os.listdir(folder)) != 0:
                for the_file in os.listdir(folder):
                    for prefix in self.prefixes:
                        if the_file.startswith(prefix):
                            raise RuntimeError(f"folder {folder} is not empty: set check_exists=False to ignore")

    def continue_trajectory(
        self, continue_from: Optional[int] = None, continue_max_delete: int = 5
    ) -> Tuple[int, Dict[str, Any]]:
        """
        Continues a simulation in a current folder (i.e. continues from the last block, or the block you specify).
        By default, takes the last block. Otherwise, takes the continue_from block

        You should initialize the class with "check_exists=False" to continue a simulation

        NOTE: This funciton does not continue the simulation itself (parameters, bonds, etc.) - it only
        manages counting the blocks and the saved files.


        Returns (block_number, data_dict) - you should start a new simulation with data_dict["pos"]


        Parameters
        ----------

        continue_from: int or None, optional (default=None)
            Block number to continue a simulation from. Default: last block found

        continue_max_delete: int (default = 5)
            Maximum number of blocks to delete if continuing a simulation.
            It is here to avoid accidentally deleting a lot of blocks.

        Returns
        -------

        (block_number, data_dict)

        block_number is a number of a current block

        data_dict is what load_URI would return on the last block of a trajectory.

        """

        uris = list_URIs(self.folder, return_dict=True)
        uri_inds = np.array(list(uris.keys()))  # making a list of all URIs and filenames
        uri_vals = np.array(list(uris.values()))
        uri_fnames = np.array([i.split("::")[0] for i in uris.values()])
        if continue_from is None:
            continue_from = int(uri_inds[-1])

        if int(continue_from) not in uris:
            raise ValueError(f"block {continue_from} not in folder")

        ind = np.nonzero(uri_inds == continue_from)[0][0]  # position of a starting block in arrays
        newdata = load_URI(str(uri_vals[ind]))

        # NB: all comparisons below are on block NUMBERS (uri_inds values),
        # never on array positions - block numbering may have gaps.
        todelete = np.nonzero(uri_inds > continue_from)[0]  # blocks strictly after the restart point
        if len(todelete) > continue_max_delete:
            raise ValueError(f"Refusing to delete {len(todelete)} blocks - set continue_max_delete accordingly")

        fnames_delete = np.unique(uri_fnames[todelete])
        # blocks at or below the restart point that live in files being
        # deleted are collateral - re-buffer them or they would be destroyed
        inds_tosave = np.nonzero(np.isin(uri_fnames, fnames_delete) & (uri_inds <= continue_from))[0]

        for saveind in inds_tosave:
            self.datas[int(uri_inds[saveind])] = load_URI(str(uri_vals[saveind]))
        self.counter["data"] = int(continue_from) + 1

        files = os.listdir(self.folder)  # some heuristics to infer values of counters - not crucial but maybe useful
        for prefix in self.prefixes:
            if prefix != "data":
                myfiles = [i for i in files if i.startswith(prefix)]
                inds = []
                for i in myfiles:
                    try:
                        inds.append(int(i.split("_")[-1].split(".h5")[0]))
                    except Exception:
                        pass
                    self.counter[prefix] = max(inds, default=-1) + 1

        for fdelete in fnames_delete:  # actually deleting files that we need to delete
            os.remove(fdelete)

        if len(self.datas) >= self.max_data_length:
            self.dump_data()

        return int(uri_inds[ind]), newdata

    def report(self, name: str, values: Dict[str, Any]) -> None:
        """
        Semi-internal method to be called when you need to report something

        Parameters
        ----------

        name : str
            Name of what is being reported ("data", "init_args", anything else)
        values : dict
            Dict of what to report. Accepted types are np-array-compatible,
            numbers, strings. No dicts, objects, or what cannot be converted
            to a np-array of numbers or strings/bytes.

        """
        count = self.counter.get(name, 0)

        if name not in ["data"]:
            if not self.blocks_only:
                filename = f"{name}_{count}.h5"
                with h5py.File(os.path.join(self.folder, filename), mode="w", libver="v110") as file:
                    _write_group(values, file, dset_opts=self.h5py_dset_opts)

        else:
            self.datas[count] = values
            if len(self.datas) >= self.max_data_length:
                self.dump_data()
        self.counter[name] = count + 1

    def dump_data(self) -> None:
        """Writes accumulated block data to disk and clears the buffer"""
        if len(self.datas) > 0:
            cmin = min(self.datas.keys())
            cmax = max(self.datas.keys())
            filename = f"blocks_{cmin}-{cmax}.h5"
            with h5py.File(os.path.join(self.folder, filename), mode="w", libver="v110") as file:
                for count, values in self.datas.items():
                    gr = file.create_group(str(count))
                    _write_group(values, gr, dset_opts=self.h5py_dset_opts)
            self.datas = {}
