"""Validation loss (same 16x512 wikitext-2 test tokens as the run) for noise seeds rebuilt on CPU.
base and gauss_s2 reproduce the Kaggle behavior-file values as a check.
Run from repo root: PYTHONPATH=. python scripts/noise_seed_loss.py"""
import json, sys, time
import numpy as np, torch
from rashomon_circuits.config import load_config, variant_registry
from rashomon_circuits.modeling import load_model, VariantManager
from rashomon_circuits.quant import calibration_batches

OUT = "rashomon_circuits/results/rc_out"
variants = sys.argv[1:] or ["base", "gauss_s2", "gauss_s3", "gauss_s4", "gauss_s5", "gauss_s6"]
cfg = load_config(OUT); cfg["device"] = "cpu"; cfg["transcoder_set"] = "random:16"
reg = variant_registry()
for v in variants:
    cfg["variants"].setdefault(v, reg[v])
torch.set_num_threads(8)
model = load_model(cfg)
vm = VariantManager(model, cfg)
val = calibration_batches(model, cfg, cfg["val_nseq"], cfg["val_seqlen"], split="test", seed=cfg["seed"] + 3)
res = {}
for v in variants:
    t0 = time.time(); vm.set(v)
    losses = [float(model(val[i:i + 1], return_type="loss").float()) for i in range(val.shape[0])]
    res[v] = float(np.mean(losses))
    print(f"{v:9s} val_loss={res[v]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
json.dump(res, open(f"{OUT}/results/noise_seed_loss.json", "w"), indent=1)
