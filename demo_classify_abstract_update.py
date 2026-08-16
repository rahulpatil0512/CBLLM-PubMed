"""
demo_classify_abstract.py
-------------------------
INPUT : a research-paper abstract (a paragraph of several sentences).
OUTPUT: for each sentence -> predicted CLAIM TYPE + confidence, and the
        TOP ACTIVATED CONCEPTS with their scores (CB-LLM interpretability).

Same idea as the AG News / SST2 demos, adapted for abstracts: an abstract is
split into sentences and each sentence is classified independently, because
CB-LLM is a one-sentence-in / one-label-out classifier.

Run:
    python demo_classify_abstract.py
    python demo_classify_abstract.py --sparse        # use the sparse final layer
    python demo_classify_abstract.py --topk 7        # show 7 activated concepts

Then paste an abstract and press Enter on an empty line
(or just press Enter immediately to use the built-in sample).
"""
import argparse
import re
import torch
import torch.nn.functional as F
from transformers import RobertaTokenizerFast
from modules import RobertaCBL
from utils import normalize
import config as CFG
from pubmed_loader import CLAIM_TYPE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- args ----------------
parser = argparse.ArgumentParser()
parser.add_argument("--cbl_path", type=str, default="mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt")
parser.add_argument("--sparse", action="store_true", help="use the sparse final layer (W_g_sparse)")
parser.add_argument("--topk", type=int, default=7, help="how many activated concepts to show (5-7 recommended)")
parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--dropout", type=float, default=0.1)
args = parser.parse_args()

dataset = "pubmed_rct"
acs = args.cbl_path.split("/")[0]          # e.g. mpnet_acs
backbone = args.cbl_path.split("/")[2]     # e.g. roberta_cbm
cbl_name = args.cbl_path.split("/")[-1]    # e.g. cbl_acc.pt
concept_set = CFG.concept_set[dataset]     # 200 PubMed concepts

# ---------------- label names ----------------
# class id -> short claim-type name (full names live in pubmed_loader.CLAIM_TYPE)
label_names = {
    0: "Contextual / Review claim (BACKGROUND)",
    1: "Hypothesis / Aim claim (OBJECTIVE)",
    2: "Procedural claim (METHODS)",
    3: "Experimental / Empirical claim (RESULTS)",
    4: "Interpretive claim (CONCLUSIONS)",
}

# ---------------- load model ----------------
print("\nloading model...")
tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")

model = RobertaCBL(len(concept_set), args.dropout).to(device)
model.load_state_dict(torch.load(args.cbl_path, map_location=device))
model.eval()

# normalization stats saved by train_FL.py (needed so the demo matches test accuracy)
prefix = "./" + acs + "/" + dataset + "/" + backbone + "/"
model_name = cbl_name[3:]                  # strips "cbl" -> "_acc.pt"
train_mean = torch.load(prefix + "train_mean" + model_name, map_location=device)
train_std = torch.load(prefix + "train_std" + model_name, map_location=device)

# final linear layer (dense by default, sparse with --sparse)
tag = "_sparse" if args.sparse else ""
W_g = torch.load(prefix + "W_g" + tag + model_name, map_location=device).to(device)
b_g = torch.load(prefix + "b_g" + tag + model_name, map_location=device).to(device)


def split_sentences(text):
    """Lightweight sentence splitter (no extra deps). Good enough for a demo."""
    text = text.strip().replace("\n", " ")
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) > 0]


def analyze_sentence(sentence):
    """Return (pred_class, confidence, probs, list[(concept, activation, contribution)])."""
    enc = tokenizer(sentence, padding=True, truncation=True,
                    max_length=args.max_length, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        # raw concept activations from the CBL
        raw = model(enc)                                   # [1, 200]
        # SAME post-processing the trained pipeline uses (normalize -> ReLU)
        norm, _, _ = normalize(raw.detach().cpu(), d=0, mean=train_mean.cpu(), std=train_std.cpu())
        c = F.relu(norm).to(device)                        # [1, 200]
        # final classifier
        logits = torch.matmul(c, W_g.T) + b_g              # [1, 5]
        probs = F.softmax(logits, dim=1)
        pred = int(torch.argmax(probs, dim=1).item())

    c0 = c.squeeze(0)                                      # [200]
    # contribution of each concept to the PREDICTED class = activation * weight
    contrib = c0 * W_g[pred]                                # [200]

    # rank concepts by activation strength, show topk that are actually active
    vals, idx = torch.topk(c0, max(args.topk, 1))
    rows = []
    for v, i in zip(vals, idx):
        if v.item() > 0:
            rows.append((concept_set[i.item()], float(v.item()), float(contrib[i.item()].item())))
    return pred, float(probs[0, pred].item()), probs.squeeze(0), rows


def print_class_distribution(probs):
    order = torch.argsort(probs, descending=True)
    print("   class probabilities:")
    for i in order:
        i = int(i.item())
        bar = "#" * int(round(probs[i].item() * 20))
        print(f"        {label_names[i]:<42} {probs[i].item()*100:5.1f}%  {bar}")


def run(abstract):
    sentences = split_sentences(abstract)
    print("\n" + "=" * 84)
    print(" CB-LLM  |  SCIENTIFIC CLAIM-TYPE CLASSIFICATION (PubMed 20k RCT) ")
    print("=" * 84)

    summary = []
    for k, sent in enumerate(sentences):
        pred, conf, probs, rows = analyze_sentence(sent)
        summary.append((k + 1, pred))

        print(f"\n[S{k+1}] {sent}")
        print(f"   --> PREDICTION: {label_names[pred]}   (confidence {conf*100:.1f}%)")
        print_class_distribution(probs)
        if rows:
            print(f"   top {len(rows)} activated concepts  (activation | contribution to prediction):")
            for name, act, con in rows:
                print(f"        - {name:<52} {act:6.3f} | {con:+.3f}")
        else:
            print("   (no concept activated above zero)")

    # ---- whole-abstract summary ----
    print("\n" + "-" * 84)
    print(" ABSTRACT CLAIM STRUCTURE (sentence -> claim type)")
    print("-" * 84)
    for sid, pred in summary:
        print(f"   S{sid}: {label_names[pred]}")
    print("=" * 84 + "\n")


# built-in biomedical sample (in-domain -> concepts read sensibly)
SAMPLE = (
    "Chronic low back pain is a leading cause of disability worldwide. "
    "We aimed to assess whether a 12-week exercise program reduces pain compared with usual care. "
    "Patients were randomized to the exercise group or the control group and followed for six months. "
    "Pain scores decreased by 30% in the exercise group versus 8% in controls (p<0.001). "
    "Structured exercise is an effective treatment for chronic low back pain and should be considered in routine care."
)

if __name__ == "__main__":
    print("\nPaste an abstract, then press Enter on an empty line.")
    print("(Press Enter immediately to use the built-in biomedical sample.)\n")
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
