"""Run from the repo root: PYTHONPATH=. python scripts/check_noise_agreement.py
Top-1 agreement of noise seeds with BF16 on the 60 traced prompts, rebuilt locally on CPU.
base and gauss_s0 are reproduction checks against the Kaggle behavior files / graph metadata."""
import json, sys, time
import numpy as np, torch
from rashomon_circuits.config import load_config, variant_registry
from rashomon_circuits.modeling import load_model, VariantManager, last_logits

OUT = "rashomon_circuits/results/rc_out"
variants = sys.argv[1:] or ["base", "gauss_s0", "gauss_s3", "gauss_s4", "gauss_s5", "gauss_s6"]
cfg = load_config(OUT)
cfg["device"] = "cpu"
cfg["transcoder_set"] = "random:16"           # transcoders do not enter the forward pass; avoid the download
reg = variant_registry()
for v in variants:
    cfg["variants"].setdefault(v, reg[v])
main = json.load(open(f"{OUT}/selection.json"))["main"]
prompts = {json.loads(l)["id"]: json.loads(l) for l in open(f"{OUT}/prompts.jsonl")}
base_rows = {r["id"]: r for r in json.load(open(f"{OUT}/behavior/base.json"))["rows"]}

def graph_target(v, pid):
    m = json.loads(str(np.load(f"{OUT}/graphs/{v}/{pid}.npz", allow_pickle=True)["meta"]))
    return m["target"], m["target_prob"]

torch.set_num_threads(8)
model = load_model(cfg)
vm = VariantManager(model, cfg)
res = {}
for v in variants:
    t0 = time.time()
    vm.set(v)
    rows = []
    for pid in main:
        lg = last_logits(model, model.ensure_tokenized(prompts[pid]["prompt"]))
        p = torch.softmax(lg, -1)
        tgt, tp_kaggle = graph_target(v, pid)
        top1 = int(lg.argmax())
        rows.append(dict(pid=pid, top1=top1, base_top1=base_rows[pid]["top1"], target=tgt,
                         p_target=float(p[tgt]), p_target_kaggle=tp_kaggle,
                         margin=float(torch.topk(torch.log_softmax(lg, -1), 2).values.diff().abs())))
    agree = np.mean([r["top1"] == r["base_top1"] for r in rows])
    dp = np.abs([r["p_target"] - r["p_target_kaggle"] for r in rows])
    print(f"{v:9s} agree={agree:.3f} ({sum(r['top1']==r['base_top1'] for r in rows)}/60)  "
          f"|p_local - p_kaggle| median={np.median(dp):.4f} max={dp.max():.4f}  {time.time()-t0:.0f}s", flush=True)
    for r in rows:
        if r["top1"] != r["base_top1"]:
            print("   disagree:", r["pid"], model.tokenizer.decode([r["top1"]]), "vs",
                  model.tokenizer.decode([r["base_top1"]]), f"p_target={r['p_target']:.3f}", flush=True)
    res[v] = rows
json.dump(res, open(f"{OUT}/results/noise_seed_agreement.json", "w"))
