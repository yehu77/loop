"""Evaluate Berry architecture ranks using frozen A50 and the 2022 validation panel."""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from data_audit.dynamical.freeze import digest, write
from diagnostics.a50_base_ranks import transfer
from diagnostics.ens_pairing import means, point_scores, structure
from model import ConditionalLoopDiT, ModelConfig
from train import TrainConfig

SEEDS = (42, 43, 44)
MODELS = ("base", "loop", "untied")
PREVIOUS = Path("docs/data/berry_base_mw")
BASE_RANKS = Path("docs/data/a50_base_ranks")


def read(path):
    return json.loads(path.read_bytes())


def inputs(root):
    reference = read(PREVIOUS / "run.json")
    directory = root / "dynamical_ens_multiyear"
    for split, fingerprint in reference["manifests"].items():
        if digest(directory / f"{split}.json") != fingerprint:
            raise ValueError(f"{split} manifest changed")
    template = root / "ens_pairing_v1/templates.npz"
    if digest(template) != read(PREVIOUS / "summary.json")["source_hashes"]["templates"]:
        raise ValueError("A50/HIST source changed")
    rows = read(directory / "validation.json")
    days = [date.fromisoformat(r["day"]) for r in rows]
    if len(days) != 364 or not np.all(np.diff([d.toordinal() for d in days]) == 1):
        raise ValueError("Expected 364 consecutive issue dates")
    with np.load(template) as h:
        if h["validation_days"].tolist() != [d.isoformat() for d in days]:
            raise ValueError("HIST dates changed")
        hist = h["scenarios_MW"][:, h["groups"].tolist().index("HIST")]
    targets = []
    for row in rows:
        path = directory / row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError("Validation target changed")
        joint = read(path)
        if joint["farm"] != "E_BRYBW-1" or joint["origin"] != row["day"]+"T00:00:00Z":
            raise ValueError("Target identity mismatch")
        targets.append([h["MW"] for h in joint["target_MW"]])
    return reference, days, hist, np.asarray(targets)


def endpoint(root, reference, variant, seed, days):
    reuse = (variant, seed) == ("base", 42)
    folder = root / ("berry_base_mw_s42" if reuse else f"berry_architecture_ranks/{variant}_{seed}")
    meta = read(folder / "run.json")
    if reuse and meta != reference:
        raise ValueError("Frozen BASE metadata changed")
    if digest(folder / "native.npz") != meta["native_sha256"] or digest(folder / "endpoint.pt") != meta["checkpoint_sha256"]:
        raise ValueError("Checkpoint or sample fingerprint mismatch")
    state = torch.load(folder / "endpoint.pt", weights_only=True, map_location="cpu")
    scale = tuple(reference["target_mw_scale"])
    model = ModelConfig(variant=variant, nwp_features=25)
    config = TrainConfig(seed=seed, training_protocol_version=2, ema_start_update=1000,target_mw_scale=scale)
    if (TrainConfig(**state["train_config"]) != config or ModelConfig(**state["model_config"]) != model
            or state["updates"] != 3000 or not state["ema_initialized"] or state["ema_num_averaged_updates"] != 2000
            or state["metadata"].get("failure") or meta["manifests"] != reference["manifests"]
            or meta["unit"] != "MW" or state["metadata"]["manifests"] != meta["manifests"]):
        raise ValueError("Incompatible endpoint")
    if not reuse and (meta["variant"],meta["seed"],meta["sampling_seed"]) != (variant,seed,2026):
        raise ValueError("Run seed or variant mismatch")
    with np.load(folder / "native.npz") as n:
        if n["days"].tolist() != [d.isoformat() for d in days]:
            raise ValueError("Sample date mismatch")
        native = n["power_MW"]
    if native.shape != (364,50,24) or not np.isfinite(native).all():
        raise ValueError("Incomplete native validation panel")
    cost = dict(**meta["cost"], parameters=sum(p.numel() for p in ConditionalLoopDiT(model).parameters()),
                native_sha256=meta["native_sha256"], checkpoint_sha256=meta["checkpoint_sha256"])
    return native, cost, [state["noise_rng"],state["data"]["rng"],state["data"]["order"],state["data"]["cursor"]]


def mismatch(days):
    donor = np.empty(len(days), dtype=int)
    for month in range(1,13):
        positions = np.array([i for i,d in enumerate(days) if d.month == month])
        rng = np.random.default_rng([20261207,month])
        perm = rng.permutation(positions)
        donor[perm] = np.roll(perm,-1)
    if np.any(donor == np.arange(len(days))) or len(set(donor)) != len(days):
        raise ValueError("Expected a within-month derangement")
    return donor


def score(hist, template, truth, donor_day):
    panel, tied = transfer(hist, template, donor_day)
    marginal = point_scores(panel, truth)
    for k,v in point_scores(hist, truth).items():
        np.testing.assert_array_equal(v,marginal[k])
    return dict(**means(marginal), **structure(panel,truth)), tied


def interval(paired, blocks):
    # Each column is one validation day shared by all training seeds.
    daily = np.asarray(paired).mean(axis=0)
    boot = daily.reshape(52,7).mean(1)[blocks].mean(1)
    return dict(mean=float(daily.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                per_seed=np.mean(paired,axis=1).tolist())


def run(root, out, auxiliary):
    reference, days, hist, y = inputs(root)
    old = read(BASE_RANKS / "daily.json")
    blocks = np.random.default_rng(702).integers(52,size=(10000,52))
    out.mkdir(parents=True,exist_ok=False)
    if auxiliary:
        native, _, _ = endpoint(root,reference,"base",42,days)
        donor = mismatch(days)
        records = {}
        for i,d in enumerate(days):
            j = donor[i]
            wrong,_ = score(hist[i],native[j],y[i],days[j])
            right = old[str(d)]["A50_BASE"]
            records[str(d)] = dict(donor=str(days[j]),matched=right,mismatched=wrong,
                                    delta={k:right[k]-wrong[k] for k in right})
        write(out/"daily.json",records)
        write(out/"summary.json",{k:interval([[r["delta"][k] for r in records.values()]],blocks) for k in right})
        return
    daily = {}
    costs = {}
    ties = {}
    for seed in SEEDS:
        records = {str(day):{"hist":old[str(day)]["A50_HIST"]} for day in days}
        daily[seed] = records
        costs[seed], ties[seed] = {}, {}
        for variant in MODELS:
            native, costs[seed][variant], rng = endpoint(root,reference,variant,seed,days)
            if variant == "base":
                reference_rng = rng
            else:
                for left,right in zip(reference_rng,rng):
                    np.testing.assert_array_equal(left,right)
            ties[seed][variant] = 0
            for i,d in enumerate(days):
                scores, tied = score(hist[i],native[i],y[i],d)
                if seed == 42 and variant == "base":
                    for k,v in scores.items():
                        np.testing.assert_allclose(v,old[str(d)]["A50_BASE"][k],atol=1e-10,rtol=0)
                records[str(d)][variant] = scores
                ties[seed][variant] += tied
    groups = {}
    contrasts = {}
    for variant in (*MODELS,"hist"):
        groups[variant] = {k: [float(np.mean([r[variant][k] for r in daily[s].values()])) for s in SEEDS]
                           for k in scores}
    for other in ("base","hist","untied"):
        contrasts[other] = {}
        for k in scores:
            differences = [[r["loop"][k]-r[other][k] for r in daily[s].values()] for s in SEEDS]
            for seed, values in zip(SEEDS, differences):
                for row, value in zip(daily[seed].values(), values):
                    row.setdefault(f"loop_minus_{other}", {})[k] = value
            result = interval(differences,blocks)
            result["percent"] = 100*result["mean"]/float(np.mean(groups[other][k]))
            contrasts[other][k] = result
    primary = contrasts["base"]["inc3_crps_MW"]
    advance = primary["mean"] < 0 and primary["ci95"][1] < 0 and sum(d<0 for d in primary["per_seed"]) >= 2
    write(out/"daily.json",daily)
    write(out/"summary.json",dict(seeds=SEEDS, costs=costs, per_seed_groups=groups,
        loop_minus=contrasts, exact_hours_per_panel=len(days)*24,tied_hours=ties,advance=advance))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--auxiliary",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.root,a.out,a.auxiliary)
