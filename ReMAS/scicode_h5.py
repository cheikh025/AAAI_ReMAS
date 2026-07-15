"""Dependency-light loader for SciCode numeric test targets.

This module is imported by the per-subproblem evaluation subprocess (see
``ReMAS.benchmark.scicode_evaluator.SciCodeEvaluator.evaluate_step``). It lives
at the top level of the ``ReMAS`` package — whose ``__init__`` is empty — so the
subprocess imports only ``h5py`` (and ``scipy`` lazily, for sparse targets)
instead of triggering ``ReMAS.benchmark.__init__``, which eagerly pulls in
``datasets``/``torch`` and costs seconds per process.

The logic mirrors the official SciCode repository's ``process_hdf5_to_tuple``.
"""

from __future__ import annotations

import os
from typing import Any

import h5py


def _process_hdf5_list(group: h5py.Group) -> list[Any]:
    return [group[key][()] for key in group.keys()]


def _process_hdf5_sparse_matrix(group: h5py.Group):
    import scipy.sparse  # lazy: only sparse targets need scipy

    data = group["data"][()]
    shape = tuple(group["shape"][()])
    if "row" in group and "col" in group:
        row = group["row"][()]
        col = group["col"][()]
        return scipy.sparse.coo_matrix((data, (row, col)), shape=shape)
    if "blocksize" in group:
        indices = group["indices"][()]
        indptr = group["indptr"][()]
        blocksize = tuple(group["blocksize"][()])
        return scipy.sparse.bsr_matrix(
            (data, indices, indptr),
            shape=shape,
            blocksize=blocksize,
        )
    indices = group["indices"][()]
    indptr = group["indptr"][()]
    return scipy.sparse.csr_matrix((data, indices, indptr), shape=shape)


def _process_hdf5_dict(group: h5py.Group) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key, obj in group.items():
        if isinstance(obj, h5py.Group):
            result[key] = _process_hdf5_sparse_matrix(obj["sparse_matrix"])
        elif isinstance(obj[()], bytes):
            result[key] = obj[()].decode("utf-8", errors="strict")
        else:
            try:
                result[float(key)] = obj[()]
            except ValueError:
                result[key] = obj[()]
    return result


def _process_hdf5_datagroup(group: h5py.Group):
    for key in group.keys():
        if key == "list":
            return _process_hdf5_list(group[key])
        if key == "sparse_matrix":
            return _process_hdf5_sparse_matrix(group[key])
        return _process_hdf5_dict(group)
    return None


def process_hdf5_to_tuple(
    step_id: str,
    test_num: int,
    h5py_file: str | os.PathLike[str],
) -> list[Any]:
    """Load SciCode numerical targets using the official repository format."""

    data: list[Any] = []
    with h5py.File(h5py_file, "r") as handle:
        for test_id in range(test_num):
            group_path = f"{step_id}/test{test_id + 1}"
            if group_path not in handle:
                raise FileNotFoundError(
                    f"Path {group_path!r} was not found in {h5py_file}."
                )
            group = handle[group_path]
            if not isinstance(group, h5py.Group):
                raise TypeError(f"Expected HDF5 group at {group_path!r}.")

            keys = list(group.keys())
            if len(keys) == 1:
                subgroup = group[keys[0]]
                if isinstance(subgroup, h5py.Dataset):
                    value = subgroup[()]
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", errors="strict")
                    data.append(value)
                elif isinstance(subgroup, h5py.Group):
                    data.append(_process_hdf5_datagroup(subgroup))
            else:
                values: list[Any] = []
                for key in keys:
                    subgroup = group[key]
                    if isinstance(subgroup, h5py.Dataset):
                        value = subgroup[()]
                        if isinstance(value, bytes):
                            value = value.decode("utf-8", errors="strict")
                        values.append(value)
                    elif isinstance(subgroup, h5py.Group):
                        values.append(_process_hdf5_datagroup(subgroup))
                data.append(tuple(values))
    return data
