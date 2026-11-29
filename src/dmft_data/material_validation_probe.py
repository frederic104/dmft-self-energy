"""Inspect one recorded validation archive before defining its lattice contract."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .hdf import read_quantity
from .learning.data import load_json
from .provenance import sha256_file

# Proposed locations to inspect, not asserted source semantics or a block map.
FIELDS = [
    "dft_input/SP",
    "dft_input/SO",
    "dft_input/n_corr_shells",
    "dft_input/corr_shells/0/dim",
    "dft_input/energy_unit",
    "dft_input/use_rotations",
    "dft_input/symm_op",
    "dft_input/hopping",
    "dft_input/proj_mat",
    "dft_input/n_orbitals",
    "dft_input/bz_weights",
    "dft_input/rot_mat",
    "dft_input/rot_mat_time_inv",
    "dft_symmcorr_input",
    "user_data/chemical_potential",
    "user_data/dc_imp/0/up",
    "user_data/dc_imp/0/down",
]


def inspect(prepared, experiment, source, raw_file):
    """Check validation membership and report observed layouts without fitting."""
    prepared, experiment, raw_file = map(Path, (prepared, experiment, raw_file))
    manifest = load_json(prepared / "manifest.json")
    metrics = load_json(experiment / "metrics.json")
    splits = load_json(experiment / "splits.json")
    if (
        sha256_file(prepared / "manifest.json") != metrics["prepared_manifest_sha256"]
        or sha256_file(prepared / "arrays.npz") != metrics["prepared_arrays_sha256"]
        or sha256_file(prepared / "arrays.npz") != manifest["arrays_sha256"]
    ):
        raise ValueError("Prepared artifacts do not match the experiment")
    matches = [
        i
        for i, r in enumerate(manifest["records"])
        if r["relative_source_path"] == source
    ]
    if len(matches) != 1:
        raise ValueError("Source must match exactly one prepared record")
    idx = matches[0]
    record = manifest["records"][idx]
    roles = [
        role
        for role in ("train", "validation", "test")
        if idx in splits[role]["indices"]
    ]
    if roles != ["validation"]:
        raise ValueError(
            "Source must belong exclusively to the recorded validation split"
        )
    # Also reject any replica of this group in train or test.
    group_roles = {
        role
        for role in ("train", "validation", "test")
        for i in splits[role]["indices"]
        if manifest["records"][i]["group_id"] == record["group_id"]
    }
    if group_roles != {"validation"}:
        raise ValueError("Validation group crosses recorded splits")
    if sha256_file(raw_file) != record["source_sha256"]:
        raise ValueError("Source checksum differs from prepared record")
    with np.load(prepared / "arrays.npz", allow_pickle=False) as saved:
        target, mesh = saved["targets"][idx].copy(), saved["meshes"][idx].copy()
    fields, quantities, errors = {}, {}, []
    with h5py.File(raw_file, "r") as archive:
        for path in FIELDS:
            if path not in archive:
                fields["/" + path] = {"present": False}
                continue
            obj = archive[path]
            if isinstance(obj, h5py.Group):
                fields["/" + path] = {
                    "present": True,
                    "kind": "group",
                    "keys": sorted(obj.keys()),
                }
            else:
                info = {
                    "present": True,
                    "kind": "dataset",
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                }
                if obj.size == 1 and obj.dtype.kind in "biuf":
                    value = float(np.asarray(obj[()]).reshape(-1)[0])
                    info["scalar"] = value if np.isfinite(value) else None
                fields["/" + path] = info
        for path in dict.fromkeys(
            [record["input_path"], record["target_path"], "/dmft_output/G_iw"]
        ):
            try:
                q = read_quantity(archive, path, len(mesh))
                quantities[path] = {
                    "blocks": q.blocks,
                    "shape": list(q.values.shape),
                    "same_mesh_as_prepared": np.array_equal(q.mesh, mesh),
                    "finite": bool(np.isfinite(q.values).all()),
                }
                if path == record["target_path"] and (
                    q.blocks != manifest["target_blocks"]
                    or q.values.shape != target.shape
                    or not np.array_equal(q.mesh, mesh)
                    or not np.allclose(q.values, target, rtol=1e-12, atol=1e-12)
                ):
                    raise ValueError("Raw target differs from prepared target")
            except (KeyError, ValueError, TypeError) as exc:
                # An absent G_iw does not erase otherwise valid Sigma diagnostics.
                errors.append(
                    {"path": path, "type": type(exc).__name__, "message": str(exc)}
                )
    return {
        "status": "inspection_only",
        "source": source,
        "source_sha256": record["source_sha256"],
        "group_id": record["group_id"],
        "split": "validation",
        "positive_frequency_count": len(mesh),
        "prepared_manifest_sha256": metrics["prepared_manifest_sha256"],
        "metrics_sha256": sha256_file(experiment / "metrics.json"),
        "splits_sha256_observed": sha256_file(experiment / "splits.json"),
        "probe_code_sha256": sha256_file(Path(__file__)),
        "fields": fields,
        "quantities": quantities,
        "errors": errors,
        "existing_validation_candidates": metrics["candidates"],
        "original_selected_candidate": metrics["selected_candidate"],
        "convergence_status": "not_assessed",
        "lattice_contract": "not_defined",
        "limitations": "One nominated validation run, not a group-mean re-evaluation. Existing validation scores were already used for selection. Field presence and common labels do not verify material identity, units, basis, DC or convergence. Missing optional paths may be legitimate. No SVO contract is copied; no fitting, model selection or lattice performance claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "experiment", "raw-file", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = inspect(args.prepared, args.experiment, args.source, args.raw_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["status"], args.output, "quantity errors:", len(result["errors"]))


if __name__ == "__main__":
    main()
