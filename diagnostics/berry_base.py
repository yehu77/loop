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


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    summary = json.loads((ARCHIVE / "summary.json").read_bytes())
    train, _, scale = data(root, summary, "train")
    valid, days, _ = data(root, summary, "validation")
    manifests = {s: summary["splits"][s]["sha256"] for s in ("train","validation")}
    identity = dict(unit="MW", data_fingerprint=manifests["train"], manifests=manifests,
                    target_mw_scale=scale, dataset="berry_burn_dynamical_ens_v1")
    trainer = Trainer(ModelConfig(variant="base", nwp_features=25), TrainConfig(
        training_protocol_version=2, ema_start_update=1000,target_mw_scale=scale),
        WeatherScaler.fit(train["nwp"]), "cuda")
    batches = SyntheticBatches(train,4,42)
    checkpoint = out / "endpoint.pt"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with (out / "updates.jsonl").open("x") as log:
        while trainer.updates < 3000:
            row = trainer.train_update(batches)
            print(json.dumps(row), file=log)
            if trainer.updates % 250 == 0:
                log.flush()
                trainer.save(checkpoint,batches,identity)
                print(trainer.updates,flush=True)
    torch.cuda.synchronize()
    cost = dict(train_seconds=time.monotonic()-start,train_peak_bytes=torch.cuda.max_memory_allocated(),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__), updates=trainer.updates,
                skipped=trainer.skipped, ema_averaged=trainer.ema_num_averaged_updates)
    fitted, _, metadata = Trainer.load(checkpoint, "cuda", expected_data_fingerprint=manifests["train"],
                                      expected_variant="base",expected_ema_start_update=1000)
    if metadata != identity or fitted.config.target_mw_scale != scale or fitted.updates != 3000:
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
    args = parser.parse_args()
    run(args.root,args.output)
