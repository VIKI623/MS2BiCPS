# MS2BiCPS

**Tandem Mass Spectral Retrieval across Collision Energies via
Bidirectional Conditional Peak Scoring**

MS2BiCPS retrieves molecular identities by comparing tandem mass spectra acquired
at different collision energies. A shared Transformer encodes each spectrum's
peak context. An energy-conditioned scoring head assigns scores to matched and
unmatched peaks, and the query and reference contributions are combined to rank
candidate spectra.

![MS2BiCPS overview](assets/fig2.png)

## Installation

Use Python 3.11 or later and a CUDA GPU.

```bash
pip install -e .
```

## Preprocessing

Convert local NIST SDF/MSP/MSPEC exports using the InChIKey-14 splits in
`datasets/`. The script selects one HCD `[M+H]+` spectrum at each of three
collision energy levels (L/M/H) per molecule, cleans the peaks, and writes
`spectra.parquet`.

```bash
python scripts/preprocess.py \
  --raw /path/to/nist20/hr_msms_nist.SDF \
  --datasets datasets/nist20 --output data/nist20/spectra.parquet

python scripts/preprocess.py \
  --raw /path/to/nist23/exports \
  --datasets datasets/nist23 --output data/nist23/spectra.parquet
```

## Training

Train an encoder, then fine-tune the bidirectional peak scorer using all six
cross-energy directions for each query molecule:

```bash
python -m ms2bicps.train_cross_energy \
  --stage pretrain --variant global \
  --datasets datasets/nist20 --spectra data/nist20/spectra.parquet \
  --output runs/nist20/pretrain --epochs 20 --seed 42

python -m ms2bicps.train_cross_energy \
  --stage finetune --variant ms2bicps \
  --datasets datasets/nist20 --spectra data/nist20/spectra.parquet \
  --initialization runs/nist20/pretrain/encoder.pt \
  --output runs/nist20/ms2bicps --epochs 15 --seed 42
```

For NIST23, replace `nist20` with `nist23`. Checkpoints are saved as `encoder.pt`
and `model.pt` in the respective output directories.

## License

The code is released under the [Apache License 2.0](LICENSE).
