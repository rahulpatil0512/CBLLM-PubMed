"""
data_utils.py
-------------
One helper used by all CB-LLM scripts so that 'pubmed_rct' loads from local
.txt files while the original HF datasets keep working unchanged.
"""
from datasets import load_dataset as hf_load_dataset
from pubmed_loader import load_pubmed_rct

_PUBMED_CACHE = None

def load_split(dataset_name, split):
    """Return a single split as a HF Dataset with 'text' + 'label'."""
    global _PUBMED_CACHE
    if dataset_name == "pubmed_rct":
        if _PUBMED_CACHE is None:
            _PUBMED_CACHE = load_pubmed_rct()
        return _PUBMED_CACHE[split]
    return hf_load_dataset(dataset_name, split=split)
