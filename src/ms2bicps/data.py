"""Load local spectra using the InChIKey-14 dataset recipes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


DIRECTIONS = ("LM", "ML", "MH", "HM", "LH", "HL")


INPUT_POLICY = {
    "views": {
        "query": {"peak_mz_decimals": 4, "precursor_mz_decimals": 4},
        "gallery": {"peak_mz_decimals": 2, "precursor_mz_decimals": 2},
    },
    "duplicate_mz": "maximum intensity",
    "intensity": "source float32; no rounding or renormalization",
}


def load_spectra(datasets, spectra_path):
    datasets = Path(datasets)
    split_by_key = {
        key: split
        for split in ("train", "validation", "test")
        for key in (datasets / f"{split}.txt").read_text().splitlines()
    }
    spectra = pd.read_parquet(spectra_path)
    spectra["connectivity_id"] = spectra.inchikey.str[:14]
    spectra["split"] = spectra.connectivity_id.map(split_by_key)
    spectra = spectra.loc[spectra.split.notna()].reset_index(drop=True)
    spectra["row_id"] = np.arange(len(spectra))
    spectra["dataset"] = datasets.name
    return spectra


def load_queries(datasets, spectra):
    index = spectra.set_index(["connectivity_id", "energy_level"]).row_id.to_dict()
    split_by_key = spectra.set_index("connectivity_id").split.to_dict()
    records = []
    with (Path(datasets) / "candidates.jsonl").open() as handle:
        for line in handle:
            recipe = json.loads(line)
            key = recipe["query_inchikey14"]
            candidates = recipe["candidate_inchikey14"]
            positive = candidates.index(key)
            for direction in DIRECTIONS:
                rows = np.asarray([index[(candidate, direction[1])] for candidate in candidates], dtype=np.int64)
                records.append(dict(
                    dataset=Path(datasets).name,
                    split=split_by_key[key],
                    query_id=f"{key}:{direction}",
                    query_row_id=index[(key, direction[0])],
                    candidate_row_ids=rows,
                    positive_candidate_index=positive,
                    target_row_id=rows[positive],
                    energy_direction=direction,
                ))
    return pd.DataFrame(records)


def spectrum_view(table, view):
    """Render query peaks at four decimals and reference peaks at two decimals."""
    result = table.copy()
    if view == "gallery":
        peaks = []
        for mz, intensity in zip(table.mz, table.intensity):
            rounded = np.round(np.asarray(mz, dtype=np.float64), 2)
            unique_mz, indices = np.unique(rounded, return_index=True)
            peaks.append((unique_mz, np.maximum.reduceat(np.asarray(intensity), indices)))
        result["mz"] = [mz for mz, _ in peaks]
        result["intensity"] = [intensity for _, intensity in peaks]
        result["precursor_mz"] = np.round(table.precursor_mz, 2)
    return result
