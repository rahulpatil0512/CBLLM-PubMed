# CB-LLM for Scientific Claim-Type Classification (PubMed 20k RCT)

This adapts the **CB-LLM (classification)** pipeline to classify sentences from
research-paper abstracts into **claim subtypes**. We use the PubMed 20k RCT
dataset, whose five sentence roles we treat as claim types:

| RCT label   | Claim type (display)                  | class id |
|-------------|---------------------------------------|----------|
| BACKGROUND  | Contextual / Review claim             | 0        |
| OBJECTIVE   | Hypothesis / Aim claim                | 1        |
| METHODS     | Procedural claim                      | 2        |
| RESULTS     | Experimental / Empirical claim        | 3        |
| CONCLUSIONS | Interpretive claim                    | 4        |

**Input** = one abstract → split into sentences. **Output** = each sentence gets
a claim-type label + the concepts that explain it. We train CB-LLM first (exactly
like SST2/AGNews), then run a demo that takes an abstract and prints the breakdown.

> Note: RCT labels are derived from section headings (silver labels), a reasonable
> but imperfect proxy for true claim types. State this in your report.

---

## 0. Files to copy into the original `classification/` folder

Every file here is a **complete drop-in** — no hand-editing required. Just copy
all of them into the CB-LLM `classification/` directory, overwriting the originals
where names match:

- **Replaces originals:** `concepts.py`, `config.py`, `utils.py`,
  `get_concept_labels.py`, `train_CBL.py`, `train_FL.py`, `test_CBLLM.py`,
  `finetune_black_box.py`
- **New files:** `pubmed_loader.py`, `data_utils.py`, `demo_classify_abstract.py`

`concepts.py` already contains the original sst2/yelpp/agnews/dbpedia lists **plus**
a new `pubmed` list (200 concepts, 40 per class, grouped in class order — do not
reorder). `utils.py` already contains the new `pubmed_labels()` function and the
`get_labels` branch for `pubmed_rct`.

---

## 1. Environment (VS Code terminal)

```bash
cd classification
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install scikit-learn          # used for macro-F1 / per-class report
```
Recommended: CUDA 12.1, Python 3.10, PyTorch 2.2+ (same as original repo).

---

## 2. Download the dataset

```bash
git clone https://github.com/Franck-Dernoncourt/pubmed-rct.git
```
You need the folder:
```
pubmed-rct/PubMed_20k_RCT/
    train.txt  dev.txt  test.txt
```
Place the `pubmed-rct` folder inside `classification/` (or set the path):
```bash
# optional, if you put it elsewhere:
export PUBMED_DIR=/full/path/to/PubMed_20k_RCT   # only if not auto-detected
```

Verify it loads:
```bash
python pubmed_loader.py
```
You should see train/validation/test sizes and a label distribution over 0–4.

---

## 3. Train CB-LLM (same 3 steps as SST2/AGNews)

**Step 1 — Automatic Concept Scoring (ACS):**
```bash
python get_concept_labels.py --dataset pubmed_rct
```
Saves concept scores to `mpnet_acs/pubmed_rct/`.

**Step 2 — Train the Concept Bottleneck Layer (with ACC):**
```bash
python train_CBL.py --dataset pubmed_rct --automatic_concept_correction
```
Saves to `mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt`.
(Drop `--automatic_concept_correction` to train without ACC → saves `cbl.pt`.)

**Step 3 — Train the final linear predictor:**
```bash
python train_FL.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt
```

---

## Using Dataset Subsets

You can train/evaluate on a fraction of PubMed 20k RCT without changing any other
code. This is controlled by **one variable** in `pubmed_subset.py`:

```python
SUBSET_RATIO = 0.25   # 0.0 < SUBSET_RATIO <= 1.0
```

**How `SUBSET_RATIO` works**
- `0.25` → 25% of the data, `0.50` → 50%, `1.00` → the full dataset (no subset).
- Sampling is done on **whole abstracts** (not individual sentences), so each
  abstract's sentences stay together and the PubMed file format is preserved.
- A **fixed seed** (`SUBSET_SEED = 42`) makes every run for a given ratio identical
  and reproducible.

**Where subset files are stored**
Subsets are written next to the original data, each ratio in its own folder:
```
pubmed-rct/
  PubMed_20k_RCT/                 <- original (never modified)
    train.txt  dev.txt  test.txt
  PubMed_20k_RCT_subsets/
    subset_25/  train.txt dev.txt test.txt
    subset_50/  train.txt dev.txt test.txt
```

**How cached subsets are reused**
The subset is generated **once**, on the first script that loads data. On every
later run with the same ratio, the existing files are reused — nothing is
regenerated. (You'll see `[subset] reusing cached subset ...` in the log.)

**How to switch from 25% to 50%**
Just change the variable:
```python
SUBSET_RATIO = 0.50
```
A new `subset_50/` folder is created automatically; the previous `subset_25/`
folder is left untouched.

**How to use the full dataset**
```python
SUBSET_RATIO = 1.00
```
No subset is created; the original files are loaded directly.

**Commands to run after a subset is set**
Nothing special — all scripts pick up the active subset automatically. Run the
normal pipeline (optionally check the active split sizes first):
```bash
python pubmed_loader.py                                                   # prints active split sizes
python get_concept_labels.py --dataset pubmed_rct
python train_CBL.py --dataset pubmed_rct --automatic_concept_correction
python train_FL.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt
python test_CBLLM.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt --sparse
python demo_classify_abstract.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt --sparse
```
> Tip: if you change `SUBSET_RATIO` after already training, retrain (`train_CBL.py`
> → `train_FL.py`) so the model matches the new data slice.

---

## 4. Test accuracy (+ macro-F1, per-class report)

```bash
python test_CBLLM.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt --sparse
```
Reports accuracy, macro-F1, and a per-class precision/recall/F1 table.
(`--sparse` uses the sparse final layer; drop it for the dense one.)

> Use **macro-F1** as your headline metric: PubMed-RCT is class-imbalanced
> (RESULTS/METHODS dominate), so plain accuracy is misleading.

---

## 5. See input → output (the demo)

```bash
python demo_classify_abstract.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt --sparse
```
Paste an abstract, press Enter on an empty line (or just press Enter to use the
built-in sample). For each sentence you get the predicted claim type and the top
concepts that drove it, e.g.:

```
[S4] Pain scores decreased by 30% in the exercise group versus 8% in controls (p<0.001).
   -> Experimental / Empirical claim (RESULTS)
   driven by:
        - reports a p-value  (0.812)
        - states a statistically significant difference  (0.604)
        - reports a numerical outcome of the study  (0.551)
```

---

## 6. (Optional) Black-box baseline for comparison

```bash
python finetune_black_box.py --dataset pubmed_rct
python test_black_box.py --dataset pubmed_rct --model_path baseline_models/roberta/backbone_finetuned_pubmed_rct.pt
```
Note: `test_black_box.py` also calls `load_dataset`; change its data-loading line
to use `data_utils.load_split('pubmed_rct', 'test')` the same way the other scripts
do, or just compare against the numbers it prints after that one-line edit.

---

## 7. Interpretability artifacts (for the report)

```bash
python print_concept_activations.py  --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt
python print_concept_contributions.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt
```
(These two original scripts also load the test split via `load_dataset`; apply the
same one-line `load_split` swap as in the other files if you want to run them on
PubMed.)

---

## Notes / gotchas

- **Concept ordering is load-bearing.** ACC and `get_labels` assume concepts are
  in contiguous per-class blocks of 40. If you add/remove concepts, keep them
  grouped by class and update `pubmed_labels` accordingly.
- **Backbone:** defaults to `roberta-base` (768-dim, matches `modules.py`). You can
  pass `--backbone gpt2`. If you want SciBERT, that requires editing `modules.py`
  to load `allenai/scibert_scivocab_uncased` — optional, not needed to get results.
- **10-day plan:** Day 1 setup+download; Day 2 ACS; Days 3–4 CBL (+ACC) and FL;
  Day 5 test + demo; Days 6–7 baseline + ablation (with/without ACC); Days 8–9
  interpretability tables + write-up; Day 10 buffer.
```
