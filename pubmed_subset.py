"""
pubmed_subset.py
----------------
Configurable dataset subsampling for the PubMed 20k RCT extension.

WHAT THIS DOES
  - Reads the original train.txt / dev.txt / test.txt.
  - Randomly samples a fraction (SUBSET_RATIO) of the data using a FIXED SEED.
  - Writes subset .txt files in the EXACT original PubMed format.
  - Caches each ratio in its own folder so switching ratios never regenerates
    or overwrites a previous subset.

SAMPLING UNIT = ABSTRACT (not line)
  The PubMed files group sentences into abstracts, separated by '###id' header
  lines and blank lines. We sample whole abstracts so each abstract's sentences
  stay together and the file format is preserved verbatim.

This module only PREPARES files on disk. The actual loading still happens in
pubmed_loader.py, which simply points at the subset folder when a subset is
active. No training/eval/concept logic is touched.
"""

import os
import random

# ------------------------------------------------------------------ #
# SINGLE CONFIG VARIABLE
#   0.0 < SUBSET_RATIO <= 1.0
#   0.25 -> 25%, 0.50 -> 50%, 1.00 -> full dataset (no subset created)
# ------------------------------------------------------------------ #
SUBSET_RATIO = 0.25

# Fixed seed -> the same ratio always yields the same subset (reproducible).
SUBSET_SEED = 42

SPLIT_FILES = [("train", "train.txt"), ("dev", "dev.txt"), ("test", "test.txt")]


def _validate_ratio(ratio):
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"SUBSET_RATIO must be in (0.0, 1.0], got {ratio}")


def _ratio_tag(ratio):
    # 0.25 -> "subset_25", 0.50 -> "subset_50", 1.0 -> "subset_100"
    return f"subset_{int(round(ratio * 100))}"


def _read_abstracts(path):
    """
    Split a PubMed .txt file into a list of abstract blocks.
    Each block is the raw text (including its '###id' header) exactly as in the
    original file, so re-writing it preserves the format byte-for-byte.
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Abstracts are separated by blank lines. Keep non-empty blocks only.
    blocks = [b for b in content.split("\n\n") if b.strip()]
    return blocks


def _write_abstracts(path, blocks):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(blocks))
        f.write("\n")


def ensure_subset(original_dir, ratio=SUBSET_RATIO, seed=SUBSET_SEED):
    """
    Make sure a subset for `ratio` exists on disk and return the directory that
    scripts should load from.

    CACHING:
      - ratio == 1.0           -> return the original dir (no subset needed).
      - subset already cached  -> reuse it, do NOT regenerate.
      - otherwise              -> generate it once into its own ratio folder.

    Subset folders live next to the original data, e.g.:
      pubmed-rct/
        PubMed_20k_RCT/                  <- original
        PubMed_20k_RCT_subsets/
          subset_25/  train.txt dev.txt test.txt
          subset_50/  train.txt dev.txt test.txt
    """
    _validate_ratio(ratio)

    # Full dataset: nothing to create, just use the original.
    if ratio == 1.0:
        return original_dir

    parent = os.path.dirname(os.path.normpath(original_dir))
    base = os.path.basename(os.path.normpath(original_dir))
    subset_root = os.path.join(parent, base + "_subsets")
    subset_dir = os.path.join(subset_root, _ratio_tag(ratio))

    # REUSE: if all three split files already exist, do not regenerate.
    expected = [os.path.join(subset_dir, fname) for _, fname in SPLIT_FILES]
    if all(os.path.exists(p) for p in expected):
        print(f"[subset] reusing cached subset at {subset_dir} (ratio={ratio})")
        return subset_dir

    # GENERATE: sample whole abstracts with a fixed seed, per split.
    os.makedirs(subset_dir, exist_ok=True)
    print(f"[subset] generating {ratio:.0%} subset (seed={seed}) -> {subset_dir}")
    for split, fname in SPLIT_FILES:
        src = os.path.join(original_dir, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Could not find original split: {src}")
        blocks = _read_abstracts(src)
        rng = random.Random(seed)  # fresh RNG per split, fixed seed -> reproducible
        k = max(1, int(round(len(blocks) * ratio)))
        chosen = rng.sample(blocks, k)
        _write_abstracts(os.path.join(subset_dir, fname), chosen)
        print(f"  {split}: kept {k}/{len(blocks)} abstracts")

    return subset_dir
