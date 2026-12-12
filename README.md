# Rashomon Circuits

When a quantized LLM still gives the same answer as its BF16 original, does it still use the same circuit?
This repository builds attribution graphs for Gemma-2-2B and its quantized versions (INT8, NF4, GPTQ-4,
INT4), plus matched-norm noise copies. It then measures how much the graphs change compared with a
noise floor.

- Model: `google/gemma-2-2b` with the Gemma Scope 16k per-layer transcoders.
- Attribution graphs: [circuit-tracer](https://github.com/safety-research/circuit-tracer) 0.5.5.
- Quantization is simulated: each weight matrix is quantized and then dequantized back into the BF16
  model, so every version runs with the same kernels.

## Contents

```
rashomon_circuits/        the pipeline (Python package)
  config.py               presets: cpu_smoke, kaggle_smoke, course (the paper run), full
  quant.py                RTN / NF4 / GPTQ quantization, matched-norm Gaussian and shuffle controls
  graphs.py               one attribution graph per (model, prompt), pruned over a threshold grid
  metrics.py, stats.py    graph distances (d_E, d_V, weighted), bootstrap, permutation tests
  interventions.py        ablation and steering transfer tests
  adapt.py, fvu.py        transcoder re-fitting control and per-layer fit (FVU)
  stability.py            noise-seed stability of features and edges, and the AUROC results
  faithfulness.py         checks that graph predictions match measured ablation effects
  analysis.py             builds every table and figure and report.md from a finished run
  run.py, worker.py       orchestrator: resumable stages, one worker per GPU
  kaggle_cell.py          the whole project as ONE Kaggle notebook cell (generated)
  results/rc_out/         saved outputs of the paper run (see "What is included")
kaggle/                   cell template and the faithfulness cells
build_kaggle_cell.py      regenerates rashomon_circuits/kaggle_cell.py after a code change
scripts/                  follow-up analyses and the explorer data export
figures/make_figures.py   rebuilds the paper figures from the saved results
site/                     interactive explorer (index.html) and pipeline view (pipeline.html)
tests/                    unit tests (CPU, no model download)
```

## Install

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For steps 1 to 3 below you only need the CPU packages at the top of `requirements.txt`.
`circuit-tracer`, `bitsandbytes` and `datasets` are needed only for a new GPU run.

## Reproduce

### 1. Unit tests (CPU, a few seconds)

```bash
python -m pytest tests -q
```

### 2. Paper figures from the saved results (CPU, under a minute)

```bash
python figures/make_figures.py
```

This writes `figures/figs/`: the pipeline figure (Fig. 1), the noise-floor CDFs, the dose-response
plot, the survival-by-stability plot, and copies of the analysis figures. It also prints the numbers
behind each plot, for example the median d_E per model and the survival rate per stability level.

The tables, the verdict on each hypothesis and all headline numbers are already in
`rashomon_circuits/results/rc_out/results/`:

| File | What it holds |
|---|---|
| `report.md` | full report: verdict per hypothesis, all tables |
| `summary.json` | headline numbers in machine-readable form |
| `distances.csv` | graph distance for every (prompt, model, threshold) |
| `interventions.csv` | ablation and steering transfer per prompt and model |
| `s1_certificate.json`, `s3_deployer_certificate.json`, `s4_certificate_causal.json` | stability results (AUROC, held-out seed, deployer setting, pre-registered causal test) |
| `faith_analysis.json` | faithfulness by stability |
| `tables/*.csv`, `figs/*` | every table and figure from `analysis.py` |

### 3. Interactive explorer (no build step)

```bash
cd site && python -m http.server 8000
# open http://localhost:8000/index.html and http://localhost:8000/pipeline.html
```

### 4. The full pipeline from scratch (GPU)

The paper run took about 11 h on Kaggle's free **GPU T4 x2**. You need a Hugging Face token that has
accepted the Gemma-2 licence.

**On Kaggle (the setup used for the paper):**

1. Create a notebook. Set **Accelerator = GPU T4 x2** and **Internet = On**.
2. Under **Add-ons → Secrets**, add `HF_TOKEN`.
3. Paste the whole of `rashomon_circuits/kaggle_cell.py` into one code cell. Set `PRESET = "course"`.
4. Click **Save Version → Save & Run All (Commit)**. When it finishes, download `rashomon_results.zip`
   from the Output tab and unzip it to `rashomon_circuits/results/rc_out`.
5. If the run stops at the 12 h limit, nothing that finished is lost. Turn `rc_out` into a Kaggle
   dataset, set `RESUME_FROM = "/kaggle/input/<dataset>/rc_out"` and run the cell again.

The extensions run on top of a finished run. Set `RESUME_FROM` to it, then:

- `EXTENSION_ONLY = True` runs the noise-seed stability study (about 2.5 h).
- `S4V2_ONLY = True` runs the pre-registered causal test.
- `FAITH_VARIANTS = ["base", "int4_rtn"]` or `FAITH32 = True` runs the faithfulness checks.

The `kaggle/faith_*.py` files are ready-made cells for these runs; set `RESUME_FROM` in each one first.

**On any CUDA machine:**

```bash
python -m rashomon_circuits.run --preset cpu_smoke --out runs/smoke --gpus 0 --workers 2   # CPU check: GPT-2, random transcoders
python -m rashomon_circuits.run --preset course --out runs/course     # paper run, uses all visible GPUs
python -m rashomon_circuits.analysis --out runs/course                # re-run only the analysis
python -m rashomon_circuits.run --out runs/course --stages graphs,analysis   # selected stages only
```

The stages are behavior, select, graphs, interventions, controls and analysis. Each unit of work is saved
as its own file, so you can stop a run and start it again.

After a full run, the follow-up scripts run from the repository root:

```bash
PYTHONPATH=. python scripts/export_site_data.py runs/course site/data.json     # explorer data
PYTHONPATH=. python scripts/fetch_np_features.py runs/course site/features.json # Neuronpedia labels
PYTHONPATH=. python scripts/analyze_faith.py <faith output dir> ...
python figures/make_figures.py --out runs/course
```

Several scripts in `scripts/` (`cv_extras_edges.py`, `rank_baseline_edges.py`) read
`rashomon_circuits/results/rc_out` directly.

After you edit any file in `rashomon_circuits/`, run `python build_kaggle_cell.py` to regenerate the
Kaggle cell.

## What is included and what is not

Included: all code, the run configuration (`config.json`), the 60 traced prompts and the prompt
selection, the behaviour files (answers and losses for every model), the intervention, FVU and adaptation
outputs, run logs, and every result table and figure.

Not included: the raw attribution graphs (`graphs/`, 4.4 GB) and the raw faithfulness ablations. These
inputs are needed only to re-run `analysis.py`, `export_site_data.py`, `analyze_faith.py` or the stability
scripts. Step 4 regenerates them. Without them, `make_figures.py` skips only the unused circuit panel.

## Determinism

All prompts, noise draws and GPTQ calibration samples come from fixed seeds (`seed: 0` in `config.json`;
the noise copies use seeds `gauss_s0` to `gauss_s6`). GPU attribution is not bit-exact across GPU types,
so a new run should match the saved distances in distribution, not to the last digit. `logs/dtype_check_*.json`
records the dtypes and the GPU the paper run used.
