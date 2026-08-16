import os
os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["HF_DATASETS_DISABLE_CACHING"] = "1"

import argparse
import torch
import numpy as np

from transformers import (
    RobertaTokenizerFast,
    RobertaModel,
    GPT2TokenizerFast,
    GPT2Model
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

import config as CFG
from modules import Roberta_Baseline, GPT2_Baseline, MLP
from utils import eos_pooling
from data_utils import load_split

parser = argparse.ArgumentParser()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser.add_argument("--dataset", type=str, default="pubmed_rct")
parser.add_argument(
    "--model_path",
    type=str,
    default="baseline_models/roberta/backbone_finetuned_pubmed_rct.pt"
)

parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--tune_mlp_only", action=argparse.BooleanOptionalAction)
parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--num_workers", type=int, default=0)
parser.add_argument("--projection_dim", type=int, default=256)
parser.add_argument("--dropout", type=float, default=0.1)


class ClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __getitem__(self, idx):
        return {
            key: torch.tensor(values[idx])
            for key, values in self.texts.items()
        }

    def __len__(self):
        return len(self.texts["input_ids"])


def build_loaders(texts, mode):
    dataset = ClassificationDataset(texts)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=(mode == "train")
    )


if __name__ == "__main__":

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    args = parser.parse_args()

    backbone = args.model_path.split("/")[1]

    print("loading data...")

    test_dataset = load_split(args.dataset, "test")

    print("test data len:", len(test_dataset))
    print("tokenizing...")

    if "roberta" in backbone:

        tokenizer = RobertaTokenizerFast.from_pretrained(
            "roberta-base"
        )

    elif "gpt2" in backbone:

        tokenizer = GPT2TokenizerFast.from_pretrained(
            "gpt2"
        )

        tokenizer.pad_token = tokenizer.eos_token

    else:
        raise Exception(
            "backbone should be roberta or gpt2"
        )

    encoded_dataset = test_dataset.map(
        lambda e: tokenizer(
            e[CFG.example_name[args.dataset]],
            padding=True,
            truncation=True,
            max_length=args.max_length
        ),
        batched=True,
        batch_size=len(test_dataset)
    )

    encoded_dataset = encoded_dataset.remove_columns(
        [CFG.example_name[args.dataset]]
    )

    encoded_dataset = encoded_dataset[:len(encoded_dataset)]

    print("creating loader...")

    test_loader = build_loaders(
        encoded_dataset,
        mode="test"
    )

    if "roberta" in backbone:

        if args.tune_mlp_only:

            print("loading MLP...")

            mlp = MLP(
                CFG.class_num[args.dataset],
                args.projection_dim,
                args.dropout
            ).to(device)

            mlp.load_state_dict(
                torch.load(
                    args.model_path,
                    map_location=device
                )
            )

            mlp.eval()

            preLM = RobertaModel.from_pretrained(
                "roberta-base"
            ).to(device)

            preLM.eval()

        else:

            print("loading roberta...")

            LM = Roberta_Baseline(
                CFG.class_num[args.dataset],
                args.projection_dim,
                args.dropout
            ).to(device)

            LM.load_state_dict(
                torch.load(
                    args.model_path,
                    map_location=device
                )
            )

            LM.eval()

    elif "gpt2" in backbone:

        if args.tune_mlp_only:

            print("loading MLP...")

            mlp = MLP(
                CFG.class_num[args.dataset],
                args.projection_dim,
                args.dropout
            ).to(device)

            mlp.load_state_dict(
                torch.load(
                    args.model_path,
                    map_location=device
                )
            )

            mlp.eval()

            preLM = GPT2Model.from_pretrained(
                "gpt2"
            ).to(device)

            preLM.eval()

        else:

            print("loading gpt2...")

            LM = GPT2_Baseline(
                CFG.class_num[args.dataset],
                args.projection_dim,
                args.dropout
            ).to(device)

            LM.load_state_dict(
                torch.load(
                    args.model_path,
                    map_location=device
                )
            )

            LM.eval()

    else:

        raise Exception(
            "backbone should be roberta or gpt2"
        )

    print("start testing...")

    all_preds = []
    all_refs = []

    for batch in test_loader:

        refs = batch["label"].numpy()

        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        with torch.no_grad():

            if args.tune_mlp_only:

                LM_features = preLM(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"]
                ).last_hidden_state

                if "roberta" in backbone:

                    LM_features = LM_features[:, 0, :]

                elif "gpt2" in backbone:

                    LM_features = eos_pooling(
                        LM_features,
                        batch["attention_mask"]
                    )

                p = mlp(LM_features)

            else:

                p = LM(batch)

        pred = torch.argmax(
            p,
            dim=-1
        ).cpu().numpy()

        all_preds.extend(pred)
        all_refs.extend(refs)

    acc = accuracy_score(
        all_refs,
        all_preds
    )

    macro_f1 = f1_score(
        all_refs,
        all_preds,
        average="macro"
    )

    print("\nAccuracy:", acc)
    print("Macro-F1:", macro_f1)

    print("\nPer-class report:\n")

    print(
        classification_report(
            all_refs,
            all_preds,
            target_names=CFG.concepts_from_labels[
                args.dataset
            ],
            digits=4
        )
    )