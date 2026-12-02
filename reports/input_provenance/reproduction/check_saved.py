"""Read existing WSL artifacts; print only reviewed scalar diagnostics, never arrays."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path.home() / "projects/dmft-self-energy"
sys.path.insert(0, str(root / "src"))
from dmft_data.material_group_diagnostic import decompose
from dmft_data.material_reference import evaluate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checked(folder, name, expected):
    actual = digest(folder / name)
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {name}")
    return actual

pilot = root / "reports/local/cvo_validation_v2"
ref = pilot / "reference"
summary = json.loads((ref / "summary.json").read_text())
for name, sha in summary["artifacts_sha256"].items():
    checked(ref, name, sha)
with np.load(ref / "normalized_input.npz", allow_pickle=False) as data:
    arrays = dict(data)
calculated, rows = evaluate(arrays)
with np.load(ref / "reference_comparison.npz", allow_pickle=False) as saved:
    for key in calculated:
        np.testing.assert_allclose(calculated[key], saved[key], rtol=1e-12, atol=1e-12)
report = {
    "scope": "Recomputed saved CVO reference and group errors; no fitting or checkpoint loading.",
    "source_sha256": summary["source_sha256"],
    "reference_summary_sha256": digest(ref / "summary.json"),
    "reference_rms": float(np.sqrt(np.mean([r["rms"]**2 for r in rows]))),
    "reference_first_8_rms": float(np.sqrt(np.mean([r["first_8_rms"]**2 for r in rows]))),
    "unverified_contract": summary["unverified_contract"],
    "group_results": [],
}
for candidate in range(4):
    folder = pilot / f"candidate_{candidate}_seed_0"
    s = json.loads((folder / "summary.json").read_text())
    for name, sha in s["group_diagnostic_artifacts_sha256"].items():
        checked(folder, name, sha)
    with np.load(folder / "group_diagnostic.npz", allow_pickle=False) as a:
        terms, group_rows = decompose(a["selected_prediction"], a["selected_target"], a["group_prediction"], a["group_target"])
        for key, value in terms.items():
            np.testing.assert_allclose(value, a[key], rtol=1e-12, atol=1e-12)
        input_shift = float(np.sqrt(np.mean(abs(a["selected_input"]-a["group_input"])**2)))
    saved_rows = list(csv.DictReader((folder / "group_diagnostic.csv").open()))
    for row, saved in zip(group_rows, saved_rows, strict=True):
        for key, value in row.items():
            if key != "window":
                np.testing.assert_allclose(value, float(saved[key]), rtol=1e-10, atol=1e-12)
    report["group_results"].append({"candidate": candidate, "model": s["model"], "actual_dimension": s["actual_latent_dimension"], "input_shift_rms": input_shift, **group_rows[0]})
comparison = json.loads((pilot / "comparison/summary.json").read_text())
for name, sha in comparison["artifacts_sha256"].items():
    checked(pilot / "comparison", name, sha)
pilot_rows = list(csv.DictReader((pilot / "comparison/comparison.csv").open()))
report["saved_propagation_aggregates"] = []
for candidate in range(4):
    selected = [r for r in pilot_rows if int(r["candidate"]) == candidate and r["case"] == "full"]
    report["saved_propagation_aggregates"].append({"candidate": candidate, **{key: float(np.sqrt(np.mean([float(r[key])**2 for r in selected]))) for key in ("sigma_rms", "propagated_g_rms", "total_g_rms")}})
# Small, explicitly scoped metadata only. Do not serialize HDF5 numerical arrays.
source = root / "data/raw/hdf5/SVO/svo_beta40_nwarmup100000.h5"
report["svo_source_sha256"] = digest(source)
with h5py.File(source, "r") as h:
    report["svo_top_level_groups"] = list(h)
    small = {}
    for group in ("user_data", "dmft_output", "dft_input"):
        if group not in h:
            continue
        for name, value in h[group].items():
            if isinstance(value, h5py.Dataset) and value.size <= 8:
                v = value[()]
                if value.dtype.kind in "biuf":
                    small[f"/{group}/{name}"] = np.asarray(v).tolist()
                elif value.dtype.kind in "SU" or isinstance(v, bytes):
                    small[f"/{group}/{name}"] = str(v)[:250]
    report["svo_small_metadata"] = small
report["versions"] = {"numpy": np.__version__, "h5py": h5py.__version__}
print(json.dumps(report, indent=2, allow_nan=False))
