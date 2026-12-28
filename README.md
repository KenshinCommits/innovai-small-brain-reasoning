# Small Brain, Big Reasoning: team handoff

We are fine-tuning a small open model (at most 2.0B parameters) to solve logic and aptitude puzzles for Innov-AI-tion 2027 (Elan & nVision, IIT Hyderabad). This guide gets you from zero to running experiments on Kaggle's free T4 GPUs.

**Status:** the starter kit is unpacked and the local proxy test split works. The baseline and the first proxy experiment are done. **The untrained model is still our best candidate** (proxy objective 0.3381); fine-tuning at `lr 5e-5` dropped it to 0.1517. See [Experiments](#experiments).

> **Keep everything private until the deadline:** this repo, the Kaggle dataset, the notebooks and the weights.

## Rules summary

The official problem statement is binding. If it disagrees with this list, follow it.

- **Model size:** at most 2.0B parameters in total, counting the base model and any unmerged adapter.
- **Output length:** at most 1,024 new tokens per generation call. The scorer reads the last `ANSWER:` line, which must hold only the answer (64 characters or fewer).
- **Time:** the whole run, including model loading, must finish within 120 minutes. It runs offline on one RTX 4000 Ada (20 GB), with about 2,000 puzzles.
- **No outside help at inference:** no solvers, code execution, retrieval, lookup tables or internet. Code must not parse the puzzle text; it may only pass it to the model.
- **Training data:** any source is allowed, but we must disclose every dataset and model, and share any data we generate.

## Scoring

```
objective = seen^0.3 * harder^0.3 * unseen^0.4
```

Each term is accuracy averaged over the puzzle families in that split. Because the terms are multiplied, a collapse on one split drags down the whole score.

Organisers' baselines for Qwen3-1.7B:

| Model | Objective |
|---|---|
| Untrained (zero-shot) | ~0.245 |
| Naive LoRA fine-tuning | ~0.213 |

**Naive fine-tuning makes the score worse**, because it hurts unseen puzzle types. Always compare against the untrained model, not only against our previous run.

## What is in the workspace

| Path | Purpose |
|---|---|
| `make_proxy.py` | Builds our local stand-in for the hidden test |
| `small_brain_big_reasoning_starter_kit/` | Organisers' kit; leave it unmodified and copy a script out before changing it |
| `.../quickstart.ipynb` | End-to-end baseline notebook for Kaggle |
| `.../train_sft.py` | LoRA fine-tuning |
| `.../solve.py` | Inference, in the required submission format |
| `.../evaluate.py` | Official scorer |
| `.../validate.py` | Checks output files before submission |

Git does not track the starter kit zip or `train.jsonl` (about 53 MB). Get `starter kit.zip` from the team or the organisers.

## The proxy split

The labelled dev set has no `seen`, `harder` or `unseen` labels, so it cannot give us the real objective. `make_proxy.py` imitates the hidden test by holding out two families and the hardest level. From the workspace root, with the kit unzipped:

```bash
python3 make_proxy.py small_brain_big_reasoning_starter_kit
```

Expected output:

```
train 23739 {'seen': 458, 'harder': 292, 'unseen': 250}
```

| File created | Contents |
|---|---|
| `proxy_train.jsonl` | 23,739 training puzzles: six families, difficulty 1-2 only |
| `proxy_inputs.jsonl` | 1,000 test puzzles (`id` and `question`) |
| `proxy_labels.jsonl` | The same 1,000 puzzles with answers and `split` |

- `seen`: the six training families, difficulty 1-2
- `harder`: the same six families, difficulty 3
- `unseen`: `seating` and `coding`, which are never in `proxy_train.jsonl`

## Kaggle workflow

### 1. Set up

1. Create a Kaggle account and verify your phone number, which is needed for GPU access.
2. Upload `starter kit.zip` as a **private** dataset.
3. Create a notebook by importing `quickstart.ipynb` from the kit.
4. In the notebook settings, choose a T4 GPU accelerator.
5. Choose **Add Input** and attach your kit dataset and the model **Qwen 3 → transformers → 1.7b**.

### 2. Run the baseline

Run all cells of `quickstart.ipynb`. The kit estimates about 30 minutes. It trains on 2,000 puzzles, then runs, scores and validates 200 dev puzzles.

The cells below reuse `KIT`, `BASE` and `run()` from the notebook's first code cell. Rerun that cell after any session restart.

### 3. Score the untrained model

Add this cell to score the untrained model on the same 200 puzzles:

```python
W0 = "/kaggle/working/weights_zero"
os.makedirs(W0, exist_ok=True)
if not os.path.exists(f"{W0}/base"):
    os.symlink(BASE, f"{W0}/base")
run(sys.executable, f"{KIT}/solve.py", "--input", "/kaggle/working/dev200_inputs.jsonl",
    "--output-dir", "/kaggle/working/out_zero", "--weights-dir", W0)
run(sys.executable, f"{KIT}/evaluate.py", "/kaggle/working/out_zero/predictions.csv",
    "/kaggle/working/dev200.jsonl", "--details")
```

Save both score tables. These 200 puzzles have no split labels, so `OBJECTIVE` here is plain accuracy averaged over families. **Do not compare it with 0.245 or 0.213.**

This needs `BASE` to be the attached model. If it printed as `Qwen/Qwen3-1.7B`, the model is not attached and the symlink will not work.

### 4. Build the proxy split

Put `%%writefile /kaggle/working/make_proxy.py` on the first line of a new cell, paste the contents of `make_proxy.py` below it, and run it. Then, in another cell:

```python
os.chdir("/kaggle/working")
run(sys.executable, "make_proxy.py", KIT)
```

### 5. Score the untrained model on the proxy

This is the number every experiment has to beat. It only needs to be run once.

```python
run(sys.executable, f"{KIT}/solve.py", "--input", "proxy_inputs.jsonl",
    "--output-dir", "runs/proxy_zero_out", "--weights-dir", W0)
run(sys.executable, f"{KIT}/evaluate.py", "runs/proxy_zero_out/predictions.csv",
    "proxy_labels.jsonl", "--details")
```

### 6. Train on `proxy_train.jsonl` and score

Change `NAME` for every experiment so that runs do not overwrite each other.

```python
NAME = "lr5e-5_n2000"
run(sys.executable, f"{KIT}/train_sft.py", "--model", BASE, "--train", "proxy_train.jsonl",
    "--out", f"runs/{NAME}", "--n", "2000", "--lr", "5e-5",
    "--micro-bs", "2", "--grad-accum", "8")

W = f"/kaggle/working/runs/{NAME}_weights"
os.makedirs(W, exist_ok=True)
for name, src in [("base", BASE), ("adapter", f"/kaggle/working/runs/{NAME}/adapter")]:
    if not os.path.exists(f"{W}/{name}"):
        os.symlink(src, f"{W}/{name}")

run(sys.executable, f"{KIT}/solve.py", "--input", "proxy_inputs.jsonl",
    "--output-dir", f"runs/{NAME}_out", "--weights-dir", W)
run(sys.executable, f"{KIT}/evaluate.py", f"runs/{NAME}_out/predictions.csv",
    "proxy_labels.jsonl", "--details")
run(sys.executable, f"{KIT}/validate.py", f"runs/{NAME}_out/predictions.csv",
    "proxy_inputs.jsonl", f"runs/{NAME}_out/generations.jsonl")
```

`validate.py` prints the mean tokens per puzzle, which is the first tie-breaker. Before closing the session, save or download `runs/<NAME>/adapter`, `runs/<NAME>/logs` and the scores. The logs are required for submission.

## Experiments

Change one thing at a time and add a row for every run, including failures. We need them for the ablation section of the report.

| Change | Seen | Harder | Unseen | Objective | Tokens/puzzle |
|---|---|---|---|---|---|
| Untrained Qwen3-1.7B (proxy) | 0.4488 | 0.2697 | 0.3240 | **0.3381** | 359.8 |
| Default SFT, `--n 2000` (lr `2e-4`) | | | | | |
| `--lr 5e-5 --n 2000` | 0.3067 | 0.1382 | 0.0960 | **0.1517** | 224.8 |
| Best adapter, scaled 0.25 | | | | | |
| Best adapter, scaled 0.5 | | | | | |
| Best adapter, scaled 0.75 | | | | | |
| Shorter, consistent traces | | | | | |
| With open reasoning data | | | | | |
| With synthetic puzzles | | | | | |

Both scored runs passed `validate.py`. Notes on the `lr 5e-5` run:

- No family improved, including the six it trained on.
- Empty answers rose from 119 to 375 of 1,000. Accuracy on the answered puzzles also fell, from 41% to 32%.
- We have not read the empty outputs yet, so the cause is unknown. Do that before training again.

The default SFT row is blank because that adapter must not be scored on the proxy (see [Gotchas](#gotchas)). On the first 200 dev puzzles (only `arith` and `blood`), it scored 0.3933 against 0.4827 untrained.

These are hypotheses, not proven gains (the first did not help in the run above):

1. **Gentler training:** use `--lr 5e-5 --n 2000`. Smaller changes to the model may preserve its general reasoning.
2. **LoRA scaling before merge:** weaken the adapter to 0.25, 0.5 or 0.75 of its strength. This needs no retraining; see below.
3. **Shorter, consistent traces:** rewrite the `solution` text in one compact style, which may also reduce tokens per puzzle.
4. **Openly licensed reasoning data:** mix in broader data. Check and record each licence.
5. **Synthetic generators:** write code that produces new puzzle types with step-by-step solutions. Do not generate `seating` or `coding` puzzles for proxy runs, or `unseen` stops being unseen.

To scale an adapter, copy it and reduce `lora_alpha`, which sets its strength. We have not run this cell yet:

```python
SCALE = 0.5
src, dst = f"runs/{NAME}/adapter", f"runs/{NAME}_x{SCALE}_adapter"
shutil.copytree(src, dst)
cfg = json.load(open(f"{dst}/adapter_config.json"))
cfg["lora_alpha"] *= SCALE
json.dump(cfg, open(f"{dst}/adapter_config.json", "w"), indent=2)
```

Then repeat the scoring part of step 6 with a new weights folder whose `adapter` link points to the full path of `dst`.

## Gotchas

- **Training runs out of memory on a T4 at the default batch size.** Use `--micro-bs 2 --grad-accum 8`.
- **Set Persistence to "Files only" on Kaggle.** With it off, a new session starts with an empty `/kaggle/working`; we lost an adapter this way.
- **Uninstall `torchao` before training:** `!pip uninstall -y torchao`.
- **No mid-run checkpoints.** `train_sft.py` uses `save_strategy="no"`, so a crash or timeout loses the whole run. Start with small `--n` values.
- **`solve.py` silently ignores unknown arguments.** A typo such as `--weight-dir` gives no clear warning. Check `base_model` and `adapter` in `run_info.json` after each run.
- **A missing adapter is also silent.** If `weights/adapter` does not exist, `solve.py` runs the untrained model.
- **The `unseen` proxy is noisy.** It has only two families (250 puzzles) but carries 0.4 of the weight. Do not over-read small differences.
- **Never score the quickstart adapter on the proxy.** It trained on the full `train.jsonl`, including `seating`, `coding` and difficulty 3, so its proxy score would be misleadingly high.
- **Keep the prompt identical.** The `SYSTEM` text must match in `train_sft.py` and `solve.py`.

## Before submitting

- [ ] `run_info.json` shows at most 2.0B parameters
- [ ] `validate.py` prints `VALID`, with `generations.jsonl` included
- [ ] About 2,000 puzzles finish within 120 minutes, offline
- [ ] The repo has the training code, `solve.py`, this README and the training `logs/`. `runs/` is ignored by Git, so copy the final `logs/` folder to the repo root
- [ ] Weights are uploaded as a fixed version, and their SHA-256 hashes match `run_info.json`
- [ ] All datasets, models and generated data are disclosed
