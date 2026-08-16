import torch
import torch.nn.functional as F
from transformers import RobertaTokenizerFast
from modules import RobertaCBL
import config as CFG

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LABELS
label_names = {
    0: "Negative",
    1: "Positive"
}

# LOAD CONCEPTS
concept_set = CFG.concept_set["SetFit/sst2"]

# LOAD MODEL
model = RobertaCBL(len(concept_set), 0.1).to(device)

model.load_state_dict(
    torch.load(
        "mpnet_acs/SetFit_sst2/roberta_cbm/cbl_acc.pt",
        map_location=device
    )
)

model.eval()

# LOAD FINAL LAYER
W_g = torch.load(
    "mpnet_acs/SetFit_sst2/roberta_cbm/W_g_acc.pt",
    map_location=device
).to(device)

b_g = torch.load(
    "mpnet_acs/SetFit_sst2/roberta_cbm/b_g_acc.pt",
    map_location=device
).to(device)

# TOKENIZER
tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")

print("\n==============================")
print(" SST2 CB-LLM DEMO ")
print("==============================\n")

# INPUT
text = input("Enter a sentence: ")

# TOKENIZE
encoded = tokenizer(
    text,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

encoded = {k: v.to(device) for k, v in encoded.items()}

# INFERENCE
with torch.no_grad():

    # CONCEPT ACTIVATIONS
    concept_scores = model(encoded)

    # FINAL CLASSIFIER
    logits = torch.matmul(concept_scores, W_g.T) + b_g

    probs = F.softmax(logits, dim=1)

    pred_class = torch.argmax(probs, dim=1).item()

# PRINT RESULTS
print("\n==============================")
print(" PREDICTION ")
print("==============================")

print(f"\nPredicted Sentiment: {label_names[pred_class]}")
print(f"Confidence: {probs[0][pred_class].item()*100:.2f}%")

# TOP CONCEPTS
concept_scores = concept_scores.squeeze()

top_k = 10

top_values, top_indices = torch.topk(concept_scores, top_k)

print("\n==============================")
print(" TOP ACTIVATED CONCEPTS ")
print("==============================\n")

for value, idx in zip(top_values, top_indices):
    print(f"{concept_set[idx]} : {value.item():.4f}")

print("\n==============================")