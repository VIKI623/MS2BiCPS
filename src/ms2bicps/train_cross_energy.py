"""Pretrain the spectrum encoder or fine-tune MS2BiCPS for retrieval."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ms2bicps.cross_energy_data import DIRECTIONS, SpectrumBank, evaluate, score_batch
from ms2bicps.cross_energy_model import CrossEnergyModel, EVIDENCE_MODES, VARIANTS


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+"\n")


def save_validation(output, result, epoch):
    records, directions, _, runtime = result
    records.to_parquet(output/"validation_ranks.parquet", index=False, compression="zstd")
    directions.to_csv(output/"validation_direction_metrics.csv", index=False)
    overall = {f"recall_at_{k}": float(records["rank"].le(k).mean()) for k in (1, 3, 5, 10)}
    write_json(output/"validation_summary.json", dict(epoch=epoch, aggregation="all_queries", **overall, **runtime))


def pretrain(args, bank, model, config):
    triplets = bank.identity_triplets()
    optimizer = torch.optim.AdamW(model.encoder.parameters(), lr=3e-4, weight_decay=.01)
    rng = np.random.default_rng(args.seed)
    directions = [("LMH".index(d[0]), "LMH".index(d[1])) for d in DIRECTIONS]
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        order = rng.permutation(len(triplets))
        losses, energy_counts = [], np.zeros(6, dtype=int)
        before = time.perf_counter()
        for start in range(0, len(order), args.identity_batch):
            identities = order[start:start+args.identity_batch]
            direction = int(rng.integers(6))
            a, b = directions[direction]
            energy_counts[direction] += len(identities)
            keys = np.concatenate((triplets[identities, a], bank.size+triplets[identities, b]))
            keys = torch.as_tensor(keys, device=bank.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.encoder(bank.fetch(keys))["z"]
            count = len(identities)
            loss = F.cross_entropy(z[:count] @ z[count:].T/.07, torch.arange(count, device=bank.device))
            assert torch.isfinite(loss), "Non-finite pretraining objective"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1)
            optimizer.step()
            losses.append(float(loss.detach()))
        row = dict(epoch=epoch, training_loss=float(np.mean(losses)),
                   elapsed_seconds=time.perf_counter()-before, direction_identity_draws=energy_counts.tolist())
        history.append(row)
        pd.DataFrame(history).to_csv(args.output/"history.csv", index=False)
        torch.save(dict(encoder_state=model.encoder.state_dict(), epoch=epoch, config=config), args.output/"encoder.pt")
        print(json.dumps(row), flush=True)
    save_validation(args.output, evaluate(model, bank, batch_size=args.query_batch, chunk=args.pair_chunk), args.epochs)


def finetune(args, bank, model, config):
    initial = torch.load(args.initialization, map_location="cpu", weights_only=False)
    assert initial["config"]["dataset"] == config["dataset"]
    assert initial["config"]["input_policy"] == config["input_policy"]
    saved_rows = pd.read_parquet(args.initialization.parent/"training_spectra.parquet")
    assert set(saved_rows.row_id) == set(bank.spectra.loc[bank.spectra.split.eq("train"), "row_id"])
    encoder_state = initial["encoder_state"]
    if args.variant == "ms2bicps":
        encoder_state = {key: value for key, value in encoder_state.items()
                         if key != "local_projection.weight"}
    model.encoder.load_state_dict(encoder_state)
    new_parameters = [parameter for name, parameter in model.named_parameters() if not name.startswith("encoder.")]
    groups = [dict(params=model.encoder.parameters(), lr=1e-4)]
    if new_parameters:
        groups.append(dict(params=new_parameters, lr=3e-4))
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    queries = bank.queries.loc[bank.queries.split.eq("train")].reset_index(drop=True)
    used_rows = set(queries.query_row_id)
    for candidates in queries.candidate_row_ids:
        used_rows.update(map(int, candidates))
    used = bank.spectra.loc[bank.spectra.row_id.isin(used_rows)]
    assert used.split.eq("train").all() and set(used.row_id) == used_rows
    config.update(finetuning_spectra=len(used), finetuning_identities=int(used.connectivity_id.nunique()),
                  finetuning_queries=len(queries), pretraining_epoch=initial["epoch"])
    write_json(args.output/"config.json", config)
    direction_rows = [np.flatnonzero(queries.energy_direction.eq(direction)) for direction in DIRECTIONS]
    assert all(len(rows) for rows in direction_rows)
    rng = np.random.default_rng(args.seed)
    steps = int(np.ceil(len(queries)/args.query_batch))
    history, best = [], -1.
    for epoch in range(1, args.epochs+1):
        model.train()
        losses, energy_counts = [], np.zeros(6, dtype=int)
        torch.cuda.reset_peak_memory_stats()
        before = time.perf_counter()
        for step in range(steps):
            directions = rng.integers(0, 6, size=args.query_batch)
            indices = [int(rng.choice(direction_rows[d])) for d in directions]
            energy_counts += np.bincount(directions, minlength=6)
            batch = bank.batch(queries.iloc[indices], rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = score_batch(model, bank, batch, args.pair_chunk)
            assert torch.isfinite(loss), "Non-finite complete-gallery objective"
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append([float(loss.detach()), float(norm)])
            if (step+1) % 100 == 0:
                print(json.dumps(dict(epoch=epoch, step=step+1, steps=steps,
                    retrieval_loss=float(np.mean(np.asarray(losses)[-100:, 0])))), flush=True)
        train_seconds = time.perf_counter()-before
        peak_memory = torch.cuda.max_memory_allocated()/2**30
        validation = evaluate(model, bank, batch_size=args.query_batch, chunk=args.pair_chunk)
        macro = validation[2]
        means = np.mean(losses, axis=0)
        row = dict(epoch=epoch, retrieval_loss=float(means[0]),
            gradient_norm=float(means[1]), validation_recall_at_1=macro["recall_at_1"],
            validation_recall_at_3=macro["recall_at_3"], validation_recall_at_5=macro["recall_at_5"],
            validation_recall_at_10=macro["recall_at_10"], training_seconds=train_seconds,
            peak_training_memory_gib=peak_memory, direction_query_draws=energy_counts.tolist(),
            warm_cache_ms_per_query=validation[3]["warm_cache_ms_per_query"])
        history.append(row)
        pd.DataFrame(history).to_csv(args.output/"history.csv", index=False)
        if macro["recall_at_1"] > best:
            best = macro["recall_at_1"]
            torch.save(dict(state_dict=model.state_dict(), epoch=epoch,
                            validation_recall_at_1=best, config=config), args.output/"model.pt")
            save_validation(args.output, validation, epoch)
        print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pretrain", "finetune"), required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--spectra", type=Path, required=True, help="Local spectrum table in Parquet format")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="global")
    parser.add_argument("--condition", choices=("compositional", "no_energy"), default="compositional")
    parser.add_argument("--evidence-mode", choices=EVIDENCE_MODES, default="direction_only")
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--identity-batch", type=int, default=128)
    parser.add_argument("--query-batch", type=int, default=4)
    parser.add_argument("--pair-chunk", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.epochs = args.epochs or (20 if args.stage == "pretrain" else 15)
    assert args.stage == "pretrain" or args.initialization is not None
    assert args.stage != "pretrain" or args.variant == "global"
    seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    bank = SpectrumBank(args.datasets, args.spectra, ("train", "validation"), args.device)
    model = CrossEnergyModel(args.variant, args.condition, args.evidence_mode).to(args.device)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    train = bank.spectra.loc[bank.spectra.split.eq("train")]
    config.update(dataset=bank.spectra.dataset.iloc[0], input_policy=bank.policy,
        training_spectra=len(train), training_identities=int(train.connectivity_id.nunique()),
        hidden_dimension=128, layers=3, heads=4,
        feedforward_dimension=512, peak_limit=128,
        activation="GELU", final_encoder_layer_norm=True, dropout=.1, temperature=.07,
        intensity_input="source values; square root and log1p features; no renormalization",
        encoder_inputs=["fragment_mz", "precursor_relative_mz", "intensity"],
        score_condition_inputs=["source_energy", "target_energy", "source_spectrum_role", "target_spectrum_role"],
        spectrum_role_codes={"query": 0, "reference": 1},
        score_condition_dimension=52, mass_tolerance_da=.01005,
        amp="bfloat16", mass_arithmetic="float64 before differences and Fourier features",
        encoder_learning_rate=3e-4 if args.stage == "pretrain" else 1e-4,
        scoring_learning_rate=3e-4, weight_decay=.01, gradient_clip=1.,
        selection="fixed final pretraining epoch" if args.stage == "pretrain" else "validation macro Recall@1; first best epoch",
        direction_sampling="uniform over six directions",
        total_parameters=sum(parameter.numel() for parameter in model.parameters()),
        started_at=datetime.now(timezone.utc).isoformat())
    write_json(args.output/"config.json", config)
    train[["row_id", "energy_level"]].to_parquet(args.output/"training_spectra.parquet", index=False)
    print(json.dumps(dict(stage=args.stage, variant=args.variant, training_spectra=len(train),
                          parameters=config["total_parameters"])), flush=True)
    if args.stage == "pretrain":
        pretrain(args, bank, model, config)
    else:
        finetune(args, bank, model, config)
    write_json(args.output/"training_status.json", dict(state="completed", completed_epochs=args.epochs,
                                                       stop_reason="epoch_limit", test_evaluated=False))


if __name__ == "__main__":
    main()
