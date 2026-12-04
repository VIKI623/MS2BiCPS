"""Fixed-query batches, spectrum views and complete-gallery model evaluation."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ms2bicps.data import DIRECTIONS, INPUT_POLICY, load_queries, load_spectra, spectrum_view


ENERGIES = {"L": 0, "M": 1, "H": 2}
SPECTRUM_ROLES = {"query": 0, "reference": 1}


class SpectrumBank:
    def __init__(self, datasets, spectra_path, splits, device="cuda", peaks=128):
        self.datasets = Path(datasets)
        self.device = device
        spectra = load_spectra(datasets, spectra_path)
        self.spectra = spectra.loc[spectra.split.isin(splits)].reset_index(drop=True)
        self.row_index = dict(zip(self.spectra.row_id, range(len(self.spectra))))
        self.size = len(self.spectra)
        self.policy = INPUT_POLICY
        query_table = load_queries(datasets, spectra)
        self.queries = query_table.loc[query_table.split.isin(splits)].reset_index(drop=True)
        arrays = []
        for view, spectrum_role in (("query", SPECTRUM_ROLES["query"]),
                                    ("gallery", SPECTRUM_ROLES["reference"])):
            rendered = spectrum_view(self.spectra, view)
            mz = np.zeros((self.size, peaks), dtype=np.float64)
            intensity = np.zeros((self.size, peaks), dtype=np.float32)
            mask = np.zeros((self.size, peaks), dtype=bool)
            for i, row in enumerate(rendered.itertuples(index=False)):
                selected = np.sort(np.argsort(-row.intensity, kind="stable")[:peaks])
                n = len(selected)
                mz[i, :n] = row.mz[selected]
                intensity[i, :n] = row.intensity[selected]
                mask[i, :n] = True
            precursor = rendered.precursor_mz.to_numpy(dtype=np.float64)
            arrays.append(dict(mz=mz, ell=precursor[:, None]-mz, intensity=intensity, mask=mask,
                               energy=rendered.energy_level.map(ENERGIES).to_numpy(dtype=np.int64),
                               spectrum_role=np.full(self.size, spectrum_role, dtype=np.int64)))
        self.tensors = {key: torch.as_tensor(np.concatenate([a[key] for a in arrays]), device=device)
                        for key in arrays[0]}

    def fetch(self, keys):
        return {key: value.index_select(0, keys) for key, value in self.tensors.items()}

    def identity_triplets(self, split="train"):
        selected = self.spectra.loc[self.spectra.split.eq(split)].copy()
        selected["index"] = selected.row_id.map(self.row_index)
        table = selected.pivot(index="connectivity_id", columns="energy_level", values="index")
        assert table.notna().all().all()
        return table[["L", "M", "H"]].to_numpy(dtype=np.int64)

    def batch(self, queries, rng=None):
        records = list(queries.itertuples(index=False))
        source = [self.row_index[q.query_row_id] for q in records]
        candidates, rows, columns = [], [], []
        for i, query in enumerate(records):
            n = len(query.candidate_row_ids)
            candidates.extend(self.size+self.row_index[int(row)] for row in query.candidate_row_ids)
            rows.extend([i]*n)
            columns.extend(range(n))
            if rng is not None:
                # The fixed training sampler consumes four decoy draws per query.
                negatives = np.flatnonzero(np.arange(n) != query.positive_candidate_index)
                rng.choice(negatives, 4, replace=False)
        tensor = lambda value, dtype=torch.long: torch.as_tensor(value, dtype=dtype, device=self.device)
        return dict(query_keys=tensor(source), candidate_keys=tensor(candidates),
                    pair_rows=tensor(rows), pair_columns=tensor(columns),
                    targets=tensor([q.positive_candidate_index for q in records]),
                    query_count=len(records), candidate_count=max(len(q.candidate_row_ids) for q in records))


def take(features, indices, global_only=False):
    fields = ("z",) if global_only else features.keys()
    return {key: features[key].index_select(0, indices) for key in fields}


def score_batch(model, bank, batch, chunk=32, cache=None):
    b = batch["query_count"]
    if cache is None:
        keys, inverse = torch.unique(torch.cat((batch["query_keys"], batch["candidate_keys"])),
                                     sorted=True, return_inverse=True)
        features = model.encoder(bank.fetch(keys))
        source_index = inverse[:b].index_select(0, batch["pair_rows"])
        candidate_index = inverse[b:]
    else:
        features, lookup = cache
        source_index = lookup[batch["query_keys"]].index_select(0, batch["pair_rows"])
        candidate_index = lookup[batch["candidate_keys"]]
    scores = []
    for start in range(0, len(candidate_index), chunk):
        end = start+chunk
        source = take(features, source_index[start:end], model.variant == "global")
        target = take(features, candidate_index[start:end], model.variant == "global")
        scores.append(model.score_pairs(source, target))
    values = torch.cat(scores).float()
    matrix = values.new_full((b, batch["candidate_count"]), -torch.inf)
    matrix = matrix.index_put((batch["pair_rows"], batch["pair_columns"]), values)
    retrieval = F.cross_entropy(matrix/.07, batch["targets"])
    return matrix, retrieval


@torch.inference_mode()
def build_cache(model, bank, queries, batch_size=256):
    batch = bank.batch(queries)
    keys = torch.unique(torch.cat((batch["query_keys"], batch["candidate_keys"])), sorted=True)
    parts = []
    for chunk in keys.split(batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            parts.append(model.encoder(bank.fetch(chunk)))
    cache = {field: torch.cat([part[field] for part in parts]) for field in parts[0]}
    lookup = torch.full((bank.size*2,), -1, dtype=torch.long, device=bank.device)
    lookup[keys] = torch.arange(len(keys), device=bank.device)
    return cache, lookup


def metrics(records):
    recalls = [f"recall_at_{k}" for k in (1, 3, 5, 10)]
    direction = records.groupby(["dataset", "method", "split", "energy_direction"]).agg(
        queries=("query_id", "size"), **{key: (key, "mean") for key in recalls}).reset_index()
    macro = {key: float(direction[key].mean()) for key in recalls}
    return direction, macro


@torch.inference_mode()
def evaluate(model, bank, split="validation", batch_size=4, chunk=32):
    model.eval()
    queries = bank.queries.loc[bank.queries.split.eq(split)].reset_index(drop=True)
    cache = build_cache(model, bank, queries)
    warmup = bank.batch(queries.iloc[:batch_size])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        score_batch(model, bank, warmup, chunk, cache)
    torch.cuda.synchronize()
    elapsed = 0.
    records = []
    for start in range(0, len(queries), batch_size):
        selected = queries.iloc[start:start+batch_size]
        batch = bank.batch(selected)
        torch.cuda.synchronize()
        before = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores, _ = score_batch(model, bank, batch, chunk, cache)
        torch.cuda.synchronize()
        elapsed += time.perf_counter()-before
        scores = scores.cpu().numpy()
        for i, query in enumerate(selected.itertuples(index=False)):
            values = scores[i, :len(query.candidate_row_ids)]
            assert np.isfinite(values).all()
            ranking = np.argsort(-values, kind="stable")
            rank = int(np.flatnonzero(ranking == query.positive_candidate_index)[0])+1
            records.append(dict(dataset=query.dataset, method=model.variant, split=split,
                query_id=query.query_id, query_row_id=query.query_row_id, target_row_id=query.target_row_id,
                energy_direction=query.energy_direction, gallery_size=len(values), rank=rank,
                candidate_scores=values, **{f"recall_at_{k}": int(rank<=k) for k in (1, 3, 5, 10)}))
    records = pd.DataFrame(records)
    direction, macro = metrics(records)
    runtime = dict(warm_cache_ms_per_query=1000*elapsed/len(queries), queries=len(queries),
                   candidate_pairs=int(records.gallery_size.sum()), batch_size=batch_size, pair_chunk=chunk,
                   cached_encoder=True, timing="GPU-resident cached representations; complete-gallery scoring and CE; encoder excluded",
                   gpu=torch.cuda.get_device_name(), peak_memory_gib=torch.cuda.max_memory_allocated()/2**30)
    return records, direction, macro, runtime
