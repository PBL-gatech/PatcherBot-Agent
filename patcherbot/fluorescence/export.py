"""Save and reload ROI / dF/F results.

Files written by ``save_results`` into ``out_dir``:
    dff.csv      time_s, then one column per ROI (roi_<id>)
    F_raw.csv    time_s, raw ROI fluorescence (before offset / neuropil)
    F0.csv       time_s, baseline used for dF/F
    rois.json    settings plus every ROI with its pixel lists, so the exact
                 ROIs (disks or masks) can be reloaded with ``load_rois_json``
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from patcherbot.fluorescence.rois import roi_table, validate_roi_table


def _trace_frame(t: np.ndarray, traces: np.ndarray, rois: pd.DataFrame) -> pd.DataFrame:
    data = {"time_s": np.asarray(t, dtype=np.float64)}
    for roi_id, row in zip(rois["roi_id"], np.atleast_2d(traces)):
        data[f"roi_{int(roi_id)}"] = row
    return pd.DataFrame(data)


def rois_to_records(rois: pd.DataFrame) -> list:
    return [dict(roi_id=int(r.roi_id), is_cell=bool(r.is_cell), cell_prob=float(r.cell_prob),
                 med_x=float(r.med_x), med_y=float(r.med_y), npix=int(r.npix),
                 source=str(r.source), xpix=np.asarray(r.xpix).astype(int).tolist(),
                 ypix=np.asarray(r.ypix).astype(int).tolist(),
                 lam=np.asarray(r.lam).astype(float).round(8).tolist())
            for r in rois.itertuples(index=False)]


def save_results(out_dir, t: np.ndarray, F_raw: np.ndarray, result: dict, rois: pd.DataFrame,
                 settings: Optional[dict] = None) -> Path:
    """Write the files listed in the module docstring; returns ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _trace_frame(t, result["dff"], rois).to_csv(out_dir / "dff.csv", index=False, float_format="%.6g")
    _trace_frame(t, F_raw, rois).to_csv(out_dir / "F_raw.csv", index=False, float_format="%.6g")
    _trace_frame(t, result["F0"], rois).to_csv(out_dir / "F0.csv", index=False, float_format="%.6g")
    payload = {"settings": settings or {}, "rois": rois_to_records(rois)}
    (out_dir / "rois.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return out_dir


def load_rois_json(path, shape=None) -> pd.DataFrame:
    """ROI table from a rois.json written by ``save_results``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for rec in payload["rois"]:
        rec = dict(rec)
        for key, dtype in (("xpix", np.int32), ("ypix", np.int32), ("lam", np.float32)):
            rec[key] = np.asarray(rec[key], dtype=dtype)
        rows.append(rec)
    rois = roi_table(rows)
    validate_roi_table(rois, shape)
    return rois
