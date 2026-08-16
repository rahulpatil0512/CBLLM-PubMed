import argparse
import os
import torch
from torch import nn
from transformers import RobertaTokenizerFast, RobertaModel, GPT2TokenizerFast, GPT2Model
import config as CFG
from modules import Roberta_Baseline, GPT2_Baseline, MLP
from utils import eos_pooling
from data_utils import load_split

parser = argparse.ArgumentParser()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--dataset", type=str, default="pubmed_rct")
parser.add_argument("--backbone", type=str, default="roberta", help="roberta or gpt2")
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument('--tune_mlp_only', action=argparse.BooleanOptionalAction)
parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--num_workers", type=int, default=0)
parser.add_argument("--projection_dim", type=int, default=256)
parser.add_argument("--dropout", type=float, default=0.1)

HAS_VAL = {'SetFit/sst2', 'pubmed_rct'}


class ClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __getitem__(self, idx):
        return {key: torch.tensor(values[idx]) for key, values in self.texts.items()}

    def __len__(self):
        return len(self.texts['input_ids'])


def build_loaders(texts, mode):
    dataset = ClassificationDataset(texts)
    return torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True if mode == "train" else False)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()

    print("loading data...")
    train_dataset = load_split(args.dataset, 'train')
    if args.dataset in HAS_VAL:
        val_dataset = load_split(args.dataset, 'validation')
    print("training data len: ", len(train_dataset))
    print("tokenizing...")

    if args.backbone == 'roberta':
        tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')
    elif args.backbone == 'gpt2':
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
    else:
        raise Exception("backbone should be roberta or gpt2")

    def encode(ds):
        enc = ds.map(lambda e: tokenizer(e[CFG.example_name[args.dataset]], padding=True, truncation=True, max_length=args.max_length), batched=True, batch_size=len(ds))
        enc = enc.remove_columns([CFG.example_name[args.dataset]])
        return enc[:len(enc)]

    encoded_train_dataset = encode(train_dataset)
    if args.dataset in HAS_VAL:
        encoded_val_dataset = encode(val_dataset)

    print("creating loader...")
    train_loader = build_loaders(encoded_train_dataset, mode="train")
    if args.dataset in HAS_VAL:
        val_loader = build_loaders(encoded_val_dataset, mode="valid")

    if args.backbone == 'roberta':
        if args.tune_mlp_only:
            mlp = MLP(CFG.class_num[args.dataset], args.projection_dim, args.dropout).to(device); mlp.train()
            preLM = RobertaModel.from_pretrained('roberta-base').to(device); preLM.eval()
            optimizer = torch.optim.Adam(mlp.parameters(), lr=5e-4)
        else:
            LM = Roberta_Baseline(CFG.class_num[args.dataset], args.projection_dim, args.dropout).to(device); LM.train()
            optimizer = torch.optim.Adam(LM.parameters(), lr=1e-5)
    elif args.backbone == 'gpt2':
        if args.tune_mlp_only:
            mlp = MLP(CFG.class_num[args.dataset], args.projection_dim, args.dropout).to(device); mlp.train()
            preLM = GPT2Model.from_pretrained('gpt2').to(device); preLM.eval()
            optimizer = torch.optim.Adam(mlp.parameters(), lr=5e-4)
        else:
            LM = GPT2_Baseline(CFG.class_num[args.dataset], args.projection_dim, args.dropout).to(device); LM.train()
            optimizer = torch.optim.Adam(LM.parameters(), lr=1e-5)
    else:
        raise Exception("backbone should be roberta or gpt2")

    print("start training...")
    best_loss = float('inf')
    d_name = args.dataset.replace('/', '_')
    prefix = "./baseline_models/" + ("roberta" if args.backbone == 'roberta' else "gpt2") + "/"
    if not os.path.exists(prefix):
        os.makedirs(prefix)
    epoch = CFG.finetune_mlp_epoch[args.dataset] if args.tune_mlp_only else CFG.finetune_epoch[args.dataset]

    for e in range(epoch):
        print("Epoch ", e + 1, ":")
        (mlp if args.tune_mlp_only else LM).train()
        training_loss = []
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            if args.tune_mlp_only:
                with torch.no_grad():
                    f = preLM(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
                    f = f[:, 0, :] if args.backbone == 'roberta' else eos_pooling(f, batch["attention_mask"])
                pred = mlp(f)
            else:
                pred = LM(batch)
            optimizer.zero_grad()
            loss = nn.CrossEntropyLoss(reduction='mean')(pred, batch["label"])
            loss.backward()
            optimizer.step()
            print("batch ", str(i), " loss: ", loss.detach().cpu().numpy(), end="\r")
            training_loss.append(loss.detach().cpu().numpy())
        print("training loss: ", sum(training_loss) / len(training_loss))

        # validation-based save when a val split exists
        if args.dataset in HAS_VAL:
            (mlp if args.tune_mlp_only else LM).eval()
            val_loss = []
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.no_grad():
                    if args.tune_mlp_only:
                        f = preLM(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
                        f = f[:, 0, :] if args.backbone == 'roberta' else eos_pooling(f, batch["attention_mask"])
                        pred = mlp(f)
                    else:
                        pred = LM(batch)
                    val_loss.append(nn.CrossEntropyLoss(reduction='mean')(pred, batch["label"]).detach().cpu().numpy())
            avg_val_loss = sum(val_loss) / len(val_loss)
            print("val loss: ", avg_val_loss)
            if avg_val_loss < best_loss:
                print("save model")
                best_loss = avg_val_loss
                if args.tune_mlp_only:
                    torch.save(mlp.state_dict(), prefix + "mlp_finetuned_" + d_name + ".pt")
                else:
                    torch.save(LM.state_dict(), prefix + "backbone_finetuned_" + d_name + ".pt")
        else:
            print("save model")
            if args.tune_mlp_only:
                torch.save(mlp.state_dict(), prefix + "mlp_finetuned_" + d_name + ".pt")
            else:
                torch.save(LM.state_dict(), prefix + "backbone_finetuned_" + d_name + ".pt")
