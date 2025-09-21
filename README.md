# CRAMER: Control via Request-Aware Masking for Editing Recommenders

This repo contains our implementation of CRAMER for request-aware sequential recommendation.

---

## 1) Overview & Directory Structure

```
cramer/
├── __init__.py                
├── cli.py                  
├── cul.py                    
├── train.py                
├── tools/
│   ├── apply.py            
│   ├── data_utils.py         
│   ├── gumbel.py            
│   ├── masked.py            
│   ├── spec.py           
│   └── tau.py             
└── backends/
    ├── __init__.py         
    ├── sasrec.py      
    └── bert4rec.py    
```


---

## 2) File-by-file (one-line purpose)

* `cramer/__init__.py` — Re-exports the main symbols for convenient import.
* `cramer/cli.py` — Command-line script to load a RecBole checkpoint and train CRAMER.
* `cramer/cul.py` — Request encoder (HF PLM with mean pooling; char-CNN fallback) + projection to logits.
* `cramer/train.py` — Full training loop (spec building, patching, masking, losses, STE, saving).
* `cramer/tools/apply.py` — Turn 1D gates into row/col masks and attach them to wrappers.
* `cramer/tools/data_utils.py` — Decode `req_text` from Interaction; fallback via `sid→req_text`.
* `cramer/tools/gumbel.py` — Gumbel noise + Top-k + STE composite (hard forward, soft backward).
* `cramer/tools/masked.py` — Lightweight wrappers: `MaskedFeedForward`, `MaskedLinear`.
* `cramer/tools/spec.py` — `GateMatrixSpec`, `GateSpec` definitions for row/col indexing over layers.
* `cramer/tools/tau.py` — Temperature scheduling utilities.
* `cramer/backends/__init__.py` — Backend hook protocol and `get_backend("sasrec"|"bert4rec")`.
* `cramer/backends/sasrec.py` — **RecBole-only** SASRec: find layers, build specs, patch FFN/W\_O.
* `cramer/backends/bert4rec.py` — **RecBole-only** BERT4Rec: find layers, build specs, patch FFN/W\_O.

---

## 3) Installation & Requirements

* Python ≥ 3.9
* PyTorch ≥ 1.13

```bash
pip install torch recbole transformers
```

---

## 4) Data & Checkpoints

* This code expects a **RecBole checkpoint** (`.pth`) produced by training **SASRec** or **BERT4Rec**.
* For request-aware training, your Interaction (`.inter` file) must include `req_text` (token\_seq or string) and optionally `sid`.
* The CLI rebuilds a RecBole dataset with:

  ```yaml
  load_col:
    inter: [user_id, item_id, timestamp, req_text, sid]
  ```
* If `req_text` is missing at batch time, a **sid→request** fallback is attempted via the dataset’s `.inter` file.

---

## 5) Usage

### Example: Train CRAMER on a frozen SASRec

```bash
python -m cramer.cli \
  --ckpt path/to/SASRec.pth \
  --backend sasrec \
  --mask_scope ffn \
  --plm answerdotai/ModernBERT-base \
  --rho 0.10 \
  --lambda_kl 1.0 \
  --epochs 30 \
  --batch_size 32 \
  --eval_batch_size 1024 \
  --device cuda
```

### Example: Train CRAMER on a frozen BERT4Rec

```bash
python -m cramer.cli \
  --ckpt path/to/BERT4Rec.pth \
  --backend bert4rec \
  --mask_scope both \
  --plm answerdotai/ModernBERT-base \
  --rho 0.15 \
  --lambda_kl 1.0 \
  --epochs 30 \
  --batch_size 32 \
  --eval_batch_size 1024 \
  --device cuda
```


Artifacts are saved as:

```
saved_<dataset_name>/
  <run_id>.pth  
  <run_id>.meta.json 
```

---


## 6) Disclaimer

> **This implementation is provided only for the purpose of paper submission and peer review.**

