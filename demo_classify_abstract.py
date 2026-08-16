"""
demo_classify_abstract.py
-------------------------
INPUT : a research-paper abstract (a paragraph of several sentences).
OUTPUT: each sentence labeled with its claim subtype, plus the top concepts
        that drove the prediction (the CB-LLM interpretability output).

This is a thin wrapper around the trained CB-LLM: it splits the abstract into
sentences and runs each sentence through backbone -> CBL -> sparse linear layer.

Run:
    python demo_classify_abstract.py --cbl_path mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt --sparse
Then paste an abstract and press Enter twice.
"""
import argparse
import os
import re
import torch
import torch.nn.functional as F
import numpy as np
from transformers import RobertaTokenizerFast, RobertaModel
import config as CFG
from modules import CBL, RobertaCBL
from utils import normalize
from pubmed_loader import CLAIM_TYPE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument("--cbl_path", type=str, default="mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt")
parser.add_argument('--sparse', action=argparse.BooleanOptionalAction)
parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--topk", type=int, default=3)
args = parser.parse_args()

dataset = "pubmed_rct"
acs = args.cbl_path.split("/")[0]
backbone = args.cbl_path.split("/")[2]
cbl_name = args.cbl_path.split("/")[-1]
concept_set = CFG.concept_set[dataset]


def split_sentences(text):
    # lightweight splitter; for production use nltk/spacy
    text = text.strip().replace("\n", " ")
    parts = re.split(r'(?<=[.!?])\s+', text)
    return [p.strip() for p in parts if len(p.strip()) > 0]


print("loading model...")
tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')
backbone_cbl = RobertaCBL(len(concept_set), args.dropout).to(device)
backbone_cbl.load_state_dict(torch.load(args.cbl_path, map_location=device))
backbone_cbl.eval()

prefix = "./" + acs + "/" + dataset + "/" + backbone + "/"
model_name = cbl_name[3:]
train_mean = torch.load(prefix + 'train_mean' + model_name)
train_std = torch.load(prefix + 'train_std' + model_name)

final = torch.nn.Linear(len(concept_set), CFG.class_num[dataset])
W_g_path = prefix + ("W_g_sparse" if args.sparse else "W_g") + model_name
b_g_path = prefix + ("b_g_sparse" if args.sparse else "b_g") + model_name
final.load_state_dict({"weight": torch.load(W_g_path), "bias": torch.load(b_g_path)})
W_g = torch.load(W_g_path)


def classify_sentence(sentence):
    enc = tokenizer(sentence, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        c = backbone_cbl(enc).detach().cpu()
    c, _, _ = normalize(c, d=0, mean=train_mean, std=train_std)
    c = F.relu(c)
    logits = final(c)
    pred = int(torch.argmax(logits, dim=-1))
    # concept contribution = activation * weight into the predicted class
    contrib = (c[0] * W_g[pred])
    vals, idx = contrib.topk(args.topk)
    concepts = [(concept_set[i], float(v)) for v, i in zip(vals, idx) if v > 0]
    return pred, concepts


def run(abstract):
    print("\n" + "=" * 80)
    for k, sent in enumerate(split_sentences(abstract)):
        pred, concepts = classify_sentence(sent)
        print(f"\n[S{k+1}] {sent}")
        print(f"   -> {CLAIM_TYPE[pred]}")
        if concepts:
            print("   driven by:")
            for name, w in concepts:
                print(f"        - {name}  ({w:.3f})")
    print("\n" + "=" * 80)


SAMPLE = ("Chronic low back pain is a leading cause of disability worldwide. "
          "We aimed to assess whether a 12-week exercise program reduces pain compared with usual care. "
          "Patients were randomized to the exercise group or the control group and followed for six months. "
          "Pain scores decreased by 30% in the exercise group versus 8% in controls (p<0.001). "
          "Structured exercise is an effective treatment for chronic low back pain and should be considered in routine care.")

if __name__ == "__main__":
    print("\nPaste an abstract and press Enter on an empty line. (Enter nothing to use the built-in sample.)\n")
    lines = []
    try:
        while True:
            line = input()
            if line.strip() == "":
                break
            lines.append(line)
    except EOFError:
        pass
    abstract = " ".join(lines).strip() or SAMPLE
    run(abstract)
