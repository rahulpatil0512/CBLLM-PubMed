"""
pubmed_loader.py
----------------
Loads PubMed 20k RCT from the raw .txt files into a HuggingFace DatasetDict
with the SAME shape the CB-LLM code expects: a 'text' column and an integer
'label' column.

Expected local layout (either folder name works):
    pubmed-rct/PubMed_20k_RCT/train.txt
                             /dev.txt
                             /test.txt
  (or the *_numbers_replaced_with_at_sign variant)

File format (one of these per line):
    ###24293578              <- abstract id header, skip
    BACKGROUND\tSome sentence ...
    RESULTS\tAnother sentence ...
    <blank line>            <- abstract separator, skip

SUBSET SUPPORT
  If pubmed_subset.SUBSET_RATIO < 1.0, this loader transparently loads a cached
  subset instead of the full data (the subset is created once on first use).
  Nothing else in the pipeline changes.
"""

import os
from datasets import Dataset, DatasetDict
from pubmed_subset import SUBSET_RATIO, ensure_subset

LABEL2ID = {
    "BACKGROUND": 0,
    "OBJECTIVE": 1,
    "METHODS": 2,
    "RESULTS": 3,
    "CONCLUSIONS": 4,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Human-readable "claim type" names used only for display in the demo.
CLAIM_TYPE = {
    0: "Contextual / Review claim (BACKGROUND)",
    1: "Hypothesis / Aim claim (OBJECTIVE)",
    2: "Procedural claim (METHODS)",
    3: "Experimental / Empirical claim (RESULTS)",
    4: "Interpretive claim (CONCLUSIONS)",
}


def _resolve_original_dir():
    """Find the original data folder, allowing either common name, or PUBMED_DIR."""
    env = os.environ.get("PUBMED_DIR")
    if env:
        return env
    candidates = [
        "./pubmed-rct/PubMed_20k_RCT",
        "./pubmed-rct/PubMed_20k_RCT_numbers_replaced_with_at_sign",
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "train.txt")):
            return c
    # default; will raise a clear error below if missing
    return candidates[0]


def _read_split(path):
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("###"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            label, sentence = parts[0].strip(), parts[1].strip()
            if label not in LABEL2ID or not sentence:
                continue
            texts.append(sentence)
            labels.append(LABEL2ID[label])
    return {"text": texts, "label": labels}


def load_pubmed_rct(data_dir=None):
    # Resolve the original data dir, then (if a subset is active) swap in the
    # cached subset dir. ensure_subset() creates the subset once and reuses it.
    original_dir = data_dir or _resolve_original_dir()
    active_dir = ensure_subset(original_dir, ratio=SUBSET_RATIO)

    splits = {}
    for split, fname in [("train", "train.txt"), ("validation", "dev.txt"), ("test", "test.txt")]:
        path = os.path.join(active_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Could not find {path}. Make sure the PubMed 20k RCT files exist (see README)."
            )
        splits[split] = Dataset.from_dict(_read_split(path))
    return DatasetDict(splits)


if __name__ == "__main__":
    ds = load_pubmed_rct()
    for s in ds:
        print(s, len(ds[s]))
    print("\nlabel distribution (train):")
    from collections import Counter
    print(Counter(ds["train"]["label"]))
    print("\nexample:")
    print(ds["train"][0])
