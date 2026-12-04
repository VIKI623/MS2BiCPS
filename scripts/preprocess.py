"""Convert NIST SDF/MSP/MSPEC exports into a training spectrum table."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import pandas as pd


ANCHORS = (20., 30., 40.)


def records(path):
    sdf = path.suffix.lower() == ".sdf"
    with path.open("rb") as stream:
        start, block = 0, []
        while line := stream.readline():
            offset = stream.tell() - len(line)
            if not sdf and block and (not line.strip() or line.lower().startswith(b"name:")):
                yield start, offset, b"".join(block)
                block = []
            if sdf or line.strip():
                if not block:
                    start = offset
                block.append(line)
            if sdf and line.strip() == b"$$$$":
                yield start, stream.tell(), b"".join(block)
                block = []
        if block:
            yield start, stream.tell(), b"".join(block)


def parse(block, sdf):
    text = block.decode("latin1").replace("\r\n", "\n")
    if sdf:
        fields = re.findall(r"^>\s*<([^>]+)>[^\n]*\n(.*?)(?=\n\s*\n|\Z)", text, re.M | re.S)
    else:
        header, _, peaks = text.partition("Num Peaks:")
        fields = [line.split(":", 1) for line in header.splitlines() if ":" in line]
        count, _, peaks = peaks.partition("\n")
        fields.extend([("Num Peaks", count), ("Mass Spectral Peaks", peaks)])
    return {re.sub(r"[\s_/]", "", key).lower(): value.strip() for key, value in fields}


def choose_triplet(group):
    """Select three increasing NCE values nearest 20, 30 and 40."""
    states = [(0., (), ())] + [None] * 3
    seen = set()
    for row in sorted(group, key=lambda row: (row["nce"], row["order"])):
        if row["nce"] in seen:
            continue
        seen.add(row["nce"])
        for size in range(3, 0, -1):
            previous = states[size - 1]
            if previous is None:
                continue
            proposal = (previous[0] + abs(row["nce"] - ANCHORS[size - 1]),
                        previous[1] + (row["nce"],), previous[2] + (row,))
            if states[size] is None or proposal[:2] < states[size][:2]:
                states[size] = proposal
    return states[3][2] if states[3] is not None else None


def clean_peaks(fields):
    precursor = float(fields["precursormz"])
    peaks = np.asarray(re.findall(r"^\s*([\d.+eE-]+)\s+([\d.+eE-]+)",
                                  fields["massspectralpeaks"], re.M), dtype=np.float64).reshape(-1, 2)
    peaks = peaks[np.isfinite(peaks).all(axis=1) & (peaks[:, 0] > 0)
                  & (peaks[:, 0] <= min(1000., precursor + 1.)) & (peaks[:, 1] > 0)]
    peaks = peaks[np.argsort(peaks[:, 0], kind="stable")]
    mz, indices = np.unique(peaks[:, 0], return_index=True)
    intensity = np.maximum.reduceat(peaks[:, 1], indices)
    intensity = (intensity / intensity.max()).astype(np.float32)
    mz, indices = np.unique(np.round(mz, 4), return_index=True)
    return mz, np.maximum.reduceat(intensity, indices), float(np.round(precursor, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="NIST SDF/MSP/MSPEC file or directory")
    parser.add_argument("--datasets", type=Path, required=True, help="InChIKey-14 recipe directory")
    parser.add_argument("--output", type=Path, required=True, help="Output spectra.parquet")
    args = parser.parse_args()

    wanted = {key for split in ("train", "validation", "test")
              for key in (args.datasets / f"{split}.txt").read_text().splitlines()}

    root = args.raw if args.raw.is_dir() else args.raw.parent
    if args.raw.is_file():
        paths = [args.raw]
    else:
        paths = sorted(path for path in root.rglob("*") if path.suffix.lower() in (".msp", ".mspec"))
        if not paths:
            paths = sorted(path for path in root.rglob("*") if path.suffix.lower() == ".sdf")
    groups = defaultdict(list)
    for path in paths:
        sdf = path.suffix.lower() == ".sdf"
        for index, (start, end, block) in enumerate(records(path)):
            fields = parse(block, sdf)
            key = fields.get("inchikey", "")[:14]
            if key not in wanted or fields.get("precursortype") != "[M+H]+":
                continue
            if fields.get("spectrumtype") != "MS2" or fields.get("instrumenttype", "").upper() != "HCD":
                continue
            energy = re.fullmatch(r"NCE\s*=\s*([\d.]+)\s*%(?:\s+[\d.]+\s*eV)?",
                                  fields.get("collisionenergy", ""), re.I)
            if energy is None:
                continue
            nce, precursor = float(energy[1]), float(fields["precursormz"])
            if not (nce > 0 and 0 < precursor <= 1000 and int(fields["numpeaks"]) > 0):
                continue
            instrument = fields.get("instrument", "unknown")
            record_id = fields["id"] if sdf else index
            groups[(key, instrument)].append(dict(
                path=path, start=start, end=end, nce=float(np.rint(nce)), raw_nce=nce,
                order=f"{path.relative_to(root)}:{record_id}", inchikey=fields["inchikey"]))

    selected = {}
    for (key, instrument), group in groups.items():
        triplet = choose_triplet(group)
        if triplet is None:
            continue
        error = sum(abs(row["raw_nce"] - anchor) for row, anchor in zip(triplet, ANCHORS))
        rank = (error, instrument, triplet[0]["order"])
        if key not in selected or rank < selected[key][0]:
            selected[key] = (rank, triplet)

    rows = []
    for key in sorted(wanted):
        for level, spectrum in zip("LMH", selected[key][1]):
            with spectrum["path"].open("rb") as stream:
                stream.seek(spectrum["start"])
                fields = parse(stream.read(spectrum["end"] - spectrum["start"]),
                               spectrum["path"].suffix.lower() == ".sdf")
            mz, intensity, precursor = clean_peaks(fields)
            rows.append(dict(inchikey=spectrum["inchikey"], energy_level=level,
                             mz=mz, intensity=intensity, precursor_mz=precursor))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.output, index=False, compression="zstd")
    print(f"{len(rows)} spectra from {len(wanted)} molecules -> {args.output}")


if __name__ == "__main__":
    main()
