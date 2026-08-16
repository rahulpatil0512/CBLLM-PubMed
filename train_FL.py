import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
from transformers import RobertaTokenizerFast, RobertaModel, GPT2TokenizerFast, GPT2Model
import config as CFG
from modules import CBL, RobertaCBL, GPT2CBL
from glm_saga.elasticnet import IndexedTensorDataset, glm_saga
from torch.utils.data import DataLoader, TensorDataset
from utils import normalize, eos_pooling
from data_utils import load_split

parser = argparse.ArgumentParser()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--cbl_path", type=str, default="mpnet_acs/pubmed_rct/roberta_cbm/cbl_acc.pt")
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--saga_epoch", type=int, default=500)
parser.add_argument("--saga_batch_size", type=int, default=256)

parser.add_argument("--max_length", type=int, default=512)
parser.add_argument("--num_workers", type=int, default=0)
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
    return torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                                       shuffle=True if mode == "train" else False)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parser.parse_args()

    acs = args.cbl_path.split("/")[0]
    dataset = args.cbl_path.split("/")[1] if 'sst2' not in args.cbl_path.split("/")[1] else args.cbl_path.split("/")[1].replace('_', '/')
    backbone = args.cbl_path.split("/")[2]
    cbl_name = args.cbl_path.split("/")[-1]

    print("loading data...")
    train_dataset = load_split(dataset, 'train')
    if dataset in HAS_VAL:
        val_dataset = load_split(dataset, 'validation')
    test_dataset = load_split(dataset, 'test')
    print("training data len: ", len(train_dataset))
    if dataset in HAS_VAL:
        print("val data len: ", len(val_dataset))
    print("test data len: ", len(test_dataset))
    print("tokenizing...")

    if 'roberta' in backbone:
        tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')
    elif 'gpt2' in backbone:
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
    else:
        raise Exception("backbone should be roberta or gpt2")

    def encode(ds):
        enc = ds.map(lambda e: tokenizer(e[CFG.example_name[dataset]], padding=True, truncation=True, max_length=args.max_length), batched=True, batch_size=len(ds))
        enc = enc.remove_columns([CFG.example_name[dataset]])
        return enc[:len(enc)]

    encoded_train_dataset = encode(train_dataset)
    if dataset in HAS_VAL:
        encoded_val_dataset = encode(val_dataset)
    encoded_test_dataset = encode(test_dataset)

    print("creating loader...")
    train_loader = build_loaders(encoded_train_dataset, mode="valid")
    if dataset in HAS_VAL:
        val_loader = build_loaders(encoded_val_dataset, mode="valid")
    test_loader = build_loaders(encoded_test_dataset, mode="test")

    concept_set = CFG.concept_set[dataset]

    if 'roberta' in backbone:
        if 'no_backbone' in cbl_name:
            cbl = CBL(len(concept_set), args.dropout).to(device)
            cbl.load_state_dict(torch.load(args.cbl_path, map_location=device)); cbl.eval()
            preLM = RobertaModel.from_pretrained('roberta-base').to(device); preLM.eval()
        else:
            backbone_cbl = RobertaCBL(len(concept_set), args.dropout).to(device)
            backbone_cbl.load_state_dict(torch.load(args.cbl_path, map_location=device)); backbone_cbl.eval()
    elif 'gpt2' in backbone:
        if 'no_backbone' in cbl_name:
            cbl = CBL(len(concept_set), args.dropout).to(device)
            cbl.load_state_dict(torch.load(args.cbl_path, map_location=device)); cbl.eval()
            preLM = GPT2Model.from_pretrained('gpt2').to(device); preLM.eval()
        else:
            backbone_cbl = GPT2CBL(len(concept_set), args.dropout).to(device)
            backbone_cbl.load_state_dict(torch.load(args.cbl_path, map_location=device)); backbone_cbl.eval()
    else:
        raise Exception("backbone should be roberta or gpt2")

    def get_feats(loader):
        feats = []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                if 'no_backbone' in cbl_name:
                    f = preLM(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
                    if 'roberta' in backbone:
                        f = f[:, 0, :]
                    elif 'gpt2' in backbone:
                        f = eos_pooling(f, batch["attention_mask"])
                    f = cbl(f)
                else:
                    f = backbone_cbl(batch)
                feats.append(f)
        return torch.cat(feats, dim=0).detach().cpu()

    print("get concept features...")
    train_c = get_feats(train_loader)
    if dataset in HAS_VAL:
        val_c = get_feats(val_loader)
    test_c = get_feats(test_loader)

    train_c, train_mean, train_std = normalize(train_c, d=0)
    train_c = F.relu(train_c)

    prefix = "./" + acs + "/" + dataset.replace('/', '_') + "/" + backbone + "/"
    model_name = cbl_name[3:]
    torch.save(train_mean, prefix + 'train_mean' + model_name)
    torch.save(train_std, prefix + 'train_std' + model_name)

    if dataset in HAS_VAL:
        val_c, _, _ = normalize(val_c, d=0, mean=train_mean, std=train_std)
        val_c = F.relu(val_c)
    test_c, _, _ = normalize(test_c, d=0, mean=train_mean, std=train_std)
    test_c = F.relu(test_c)

    train_y = torch.LongTensor(encoded_train_dataset["label"])
    indexed_train_ds = IndexedTensorDataset(train_c, train_y)
    if dataset in HAS_VAL:
        val_y = torch.LongTensor(encoded_val_dataset["label"])
        val_ds = TensorDataset(val_c, val_y)
    test_y = torch.LongTensor(encoded_test_dataset["label"])
    test_ds = TensorDataset(test_c, test_y)

    indexed_train_loader = DataLoader(indexed_train_ds, batch_size=args.saga_batch_size, shuffle=True)
    if dataset in HAS_VAL:
        val_loader = DataLoader(val_ds, batch_size=args.saga_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.saga_batch_size, shuffle=False)

    print("dim of concept features: ", train_c.shape[1])
    linear = torch.nn.Linear(train_c.shape[1], CFG.class_num[dataset])
    linear.weight.data.zero_(); linear.bias.data.zero_()
    STEP_SIZE = 0.05
    ALPHA = 0.99
    metadata = {'max_reg': {'nongrouped': 0.0007}}

    print("training final layer...")
    vl = val_loader if dataset in HAS_VAL else None
    output_proj = glm_saga(linear, indexed_train_loader, STEP_SIZE, args.saga_epoch, ALPHA, k=10,
                           val_loader=vl, test_loader=test_loader, do_zero=True,
                           n_classes=CFG.class_num[dataset])
    print("save weights with test acc:", output_proj['path'][-1]['metrics']['acc_test'])
    W_g = output_proj['path'][-1]['weight']
    b_g = output_proj['path'][-1]['bias']

    output_proj = glm_saga(linear, indexed_train_loader, STEP_SIZE, args.saga_epoch, ALPHA, epsilon=1, k=1,
                           val_loader=vl, test_loader=test_loader, do_zero=False,
                           n_classes=CFG.class_num[dataset], metadata=metadata, n_ex=train_c.shape[0])
    print("save the sparse weights with test acc:", output_proj['path'][0]['metrics']['acc_test'])
    W_g_sparse = output_proj['path'][0]['weight']
    b_g_sparse = output_proj['path'][0]['bias']

    torch.save(W_g, prefix + 'W_g' + model_name)
    torch.save(b_g, prefix + 'b_g' + model_name)
    torch.save(W_g_sparse, prefix + 'W_g_sparse' + model_name)
    torch.save(b_g_sparse, prefix + 'b_g_sparse' + model_name)
