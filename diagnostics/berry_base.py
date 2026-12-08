"""Train the fixed Berry Burn BASE and generate its single validation panel."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data_audit.dynamical.freeze import digest, write
from data_audit.dynamical.spread import load_split
from diagnostics.ens_pairing import ARCHIVE
from diffusion import sample_scenarios
from model import ModelConfig
from train import SyntheticBatches, TrainConfig, Trainer, WeatherScaler


def data(root, summary, split):
    x, _, y, days = load_split(root, summary, split)
    x = torch.from_numpy(x.reshape(-1, 24, 29)).float()
    return dict(nwp=torch.cat((x[:,:,:24], x[:,:,28:]), -1), calendar=x[:,:,24:28],
                y=torch.from_numpy(y.reshape(-1,24,1)).float()), days, ((float(y.mean()), float(y.std())) if split == "train" else None)


def run(root, out, variant="base", seed=42, resume=False, feature_dir=None, enhanced=None):
    out.mkdir(parents=True, exist_ok=resume)
    summary = json.loads((ARCHIVE / "summary.json").read_bytes())
    train, train_days, scale = data(root, summary, "train")
    valid, days, _ = data(root, summary, "validation")
    manifests = {s: summary["splits"][s]["sha256"] for s in ("train","validation")}
    identity = dict(unit="MW", data_fingerprint=manifests["train"], manifests=manifests,
                    target_mw_scale=scale, dataset="berry_burn_dynamical_ens_v1",
                    variant=variant, seed=seed, sampling_seed=2026)
    batches = SyntheticBatches(train,4,seed)
    checkpoint = out / "endpoint.pt"
    config = TrainConfig(seed=seed, training_protocol_version=2, ema_start_update=1000,target_mw_scale=scale)
    scaler = WeatherScaler.fit(train["nwp"])
    if (feature_dir is None) != (enhanced is None):
        raise ValueError("Specify feature cache and input switch together")
    if feature_dir is not None:
        audit = json.loads((feature_dir/"audit.json").read_bytes())
        if (audit["splits"] != manifests or digest(feature_dir/"features.npz") != audit["features_sha256"]
                or digest(feature_dir/"annual.npy") != audit["template_sha256"]):
            raise ValueError("Window feature identity mismatch")
        with np.load(feature_dir/"features.npz") as cache:
            for split, digits, batch in (("train",train_days,train),("validation",days,valid)):
                if list(digits) != cache[split+"_days"].tolist():
                    raise ValueError("Window dates differ")
                batch["nwp"] = torch.cat((batch["nwp"],torch.from_numpy(cache[split])),dim=-1)
        identity.update(weather_protocol=audit["protocol"], weather_switch=enhanced, feature_hash=audit["features_sha256"],
                        template_hash=audit["template_sha256"], columns=audit["columns"], weather_mean=audit["mean"],weather_sd=audit["std"])
        scaler = WeatherScaler(torch.cat((scaler.mean,torch.zeros(21))),torch.cat((scaler.std,torch.ones(21))))
    model = ModelConfig(variant=variant, nwp_features=train["nwp"].shape[-1],weather_disagreement=enhanced)
    def restore():
        restored, position, metadata = Trainer.load(checkpoint, "cuda", expected_data_fingerprint=manifests["train"],
            expected_variant=variant, expected_ema_start_update=1000, expected_training_protocol_version=2)
        if restored.config != config or restored.model.config != model or metadata != identity:
            raise ValueError("Berry endpoint identity mismatch")
        return restored, position

    elapsed = 0.
    history = out / "updates.jsonl"
    if resume:
        trainer, position = restore()
        batches.load_state_dict(position)
        records = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
        records = [r for r in records if r["updates"] <= trainer.updates]
        elapsed = records[-1]["elapsed_seconds"]
        history.write_text("".join(json.dumps(r)+"\n" for r in records))
    else:
        trainer = Trainer(model,config,scaler, "cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with history.open("a" if resume else "x") as log:
        while trainer.updates < 3000:
            row = trainer.train_update(batches)
            row["elapsed_seconds"] = elapsed + time.monotonic()-start
            print(json.dumps(row), file=log)
            if trainer.updates % 250 == 0:
                log.flush()
                trainer.save(checkpoint,batches,identity)
                print(trainer.updates,flush=True)
    torch.cuda.synchronize()
    cost = dict(train_seconds=elapsed+time.monotonic()-start,train_peak_bytes=torch.cuda.max_memory_allocated(),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__), updates=trainer.updates,
                skipped=trainer.skipped, ema_averaged=trainer.ema_num_averaged_updates)
    fitted, _ = restore()
    if fitted.updates != 3000:
        raise ValueError("Endpoint or target scale mismatch")
    del trainer
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    scenarios, _ = sample_scenarios(fitted.ema,fitted.schedule,
        fitted.weather_scaler.transform(valid["nwp"].cuda()),valid["calendar"].cuda(),
        scenarios=50,sampling_steps=50,chunk_size=64,
        generator=torch.Generator(device="cuda").manual_seed(2026),target_mw_scale=fitted.config.target_mw_scale)
    torch.cuda.synchronize()
    cost.update(sample_seconds=time.monotonic()-start,sample_peak_bytes=torch.cuda.max_memory_allocated())
    np.savez_compressed(out / "native.npz",days=days,power_MW=scenarios.cpu().numpy()[...,0])
    write(out / "run.json",dict(**identity, cost=cost, checkpoint_sha256=digest(checkpoint),
                                native_sha256=digest(out / "native.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=["base","loop","untied"], default="base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--enhanced", type=int, choices=(0,1))
    args = parser.parse_args()
    run(args.root,args.output,args.variant,args.seed,args.resume,args.feature_dir,
        None if args.enhanced is None else bool(args.enhanced))
