"""Leak-free task-specific BERT fine-tuning + multiclass attribution driver.

For each (split, holdout, seed) configuration, fine-tunes bert-base-uncased
from scratch strictly on that split's training documents (never exposing
held-out topics or test documents during fine-tuning), extracts frozen 768-d
pooler embeddings, and evaluates LaRank alongside batch baselines and the
fine-tuned softmax head.

Usage:
  python3 run_experiment_finetuned.py --data-dir data --split random --seed 1
  python3 run_experiment_finetuned.py --data-dir data --split leave_topic_out \
      --holdout-domain "Driverless cars" --seed 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from baselines import BASELINE_NAMES, make_baseline, multiclass_metrics
from data import (
    CLASSES,
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCES,
    leave_topic_out_split,
    load_labeled_corpus,
    random_split,
    subsample_balanced_multiclass,
)
from larank import LaRankMulticlass


class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts, self.labels = texts, labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return str(self.texts[idx]), int(self.labels[idx])


def collate(batch, tokenizer, max_length):
    texts, labels = zip(*batch)
    tok = tokenizer(list(texts), truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    return tok, torch.tensor(labels, dtype=torch.long)


def finetune(model_name, train_df, device, epochs, lr, batch_size, max_length, seed):
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(CLASSES)).to(device)
    loader = DataLoader(
        TextDataset(train_df["text"].tolist(), train_df["class_id"].tolist()),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer, max_length),
    )
    optim = AdamW(model.parameters(), lr=lr)
    n_steps = len(loader) * epochs
    sched = get_linear_schedule_with_warmup(optim, num_warmup_steps=int(0.1 * n_steps), num_training_steps=n_steps)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        for tok, y in loader:
            tok = {k: v.to(device) for k, v in tok.items()}
            y = y.to(device)
            optim.zero_grad()
            loss = loss_fn(model(**tok).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
        print(f"  fine-tune epoch {epoch + 1}/{epochs} complete", flush=True)
    return model, tokenizer


def encode_with_finetuned(model, tokenizer, texts, device, batch_size, max_length, desc):
    model.eval()
    feats, preds = [], []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = [str(t) for t in texts[i:i + batch_size]]
            tok = tokenizer(chunk, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            tok = {k: v.to(device) for k, v in tok.items()}
            out = model.bert(**tok)
            feats.append(out.pooler_output.float().cpu().numpy())
            logits = model.classifier(model.dropout(out.pooler_output))
            preds.append(logits.argmax(dim=-1).cpu().numpy())
            if (i // batch_size) % 20 == 0:
                print(f"  {desc}: {i}/{len(texts)}", flush=True)
    return np.concatenate(feats), np.concatenate(preds)


def fit_larank(Xtr, ytr, C, tau, seed, n_epochs):
    solver = LaRankMulticlass(dim=Xtr.shape[1], C=C, tau=tau, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(ytr)
    for _ in range(n_epochs):
        for idx in rng.permutation(n):
            solver.add(Xtr[idx], int(ytr[idx]), x_id=int(idx))
    return solver


def _row(tag, model_name, m, extra):
    flat = {k: v for k, v in m.items() if k not in ("confusion_matrix", "f1_per_class")}
    return {
        **tag,
        "model": model_name,
        **extra,
        **flat,
        "confusion_matrix": json.dumps(m["confusion_matrix"]),
        "f1_per_class": json.dumps(m["f1_per_class"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--split", choices=["random", "leave_topic_out"], default="random")
    ap.add_argument("--holdout-domain", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-per-class", type=int, default=1700)
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--ft-lr", type=float, default=2e-5)
    ap.add_argument("--ft-batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--larank-epochs", type=int, default=20)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1e-3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache-embeddings", default=None, help="Directory for caching fine-tuned features")
    ap.add_argument("--output-dir", default="results_finetuned")
    args = ap.parse_args()

    if args.smoke:
        args.n_per_class = 150
        args.ft_epochs = 1
        args.larank_epochs = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Multiclass attribution (leak-free fine-tuned BERT embeddings) ===", flush=True)
    df = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    df = subsample_balanced_multiclass(df, args.n_per_class, args.seed)
    if args.split == "random":
        train_df, test_df = random_split(df, test_frac=0.3, seed=args.seed)
        holdout_tag = "-"
    else:
        if not args.holdout_domain:
            raise SystemExit("--holdout-domain is required for --split leave_topic_out")
        train_df, test_df = leave_topic_out_split(df, args.holdout_domain)
        holdout_tag = args.holdout_domain
    print(f"split={args.split} holdout={holdout_tag} train={len(train_df)} test={len(test_df)}", flush=True)

    print("fine-tuning BERT strictly on training split...", flush=True)
    model, tokenizer = finetune(
        args.model_name, train_df, device, args.ft_epochs, args.ft_lr, args.ft_batch_size, args.max_length, args.seed
    )

    Xtr, ftr_pred = encode_with_finetuned(
        model, tokenizer, train_df["text"].tolist(), device, args.ft_batch_size, args.max_length, "encode train"
    )
    Xte, fte_pred = encode_with_finetuned(
        model, tokenizer, test_df["text"].tolist(), device, args.ft_batch_size, args.max_length, "encode test"
    )
    if args.cache_embeddings:
        cd = Path(args.cache_embeddings)
        cd.mkdir(parents=True, exist_ok=True)
        t = f"{args.split}_{holdout_tag.replace(' ', '_').replace('?', '')}_seed{args.seed}"
        np.save(cd / f"{t}_Xtr.npy", Xtr)
        np.save(cd / f"{t}_Xte.npy", Xte)
        np.save(cd / f"{t}_ftrpred.npy", ftr_pred)
        np.save(cd / f"{t}_ftepred.npy", fte_pred)

    ytr, yte = train_df["class_id"].to_numpy(), test_df["class_id"].to_numpy()
    n_classes = len(CLASSES)

    tag = {
        "encoder": "bert_finetuned",
        "split": args.split,
        "holdout": holdout_tag,
        "seed": args.seed,
        "n_train": len(ytr),
        "n_test": len(yte),
    }
    rows = []

    m_clf = multiclass_metrics(yte, fte_pred, n_classes)
    rows.append(_row(tag, "finetuned_classifier", m_clf, {"nsv": "-", "n_epochs": args.ft_epochs}))
    print(f"  finetuned_classifier: acc={m_clf['accuracy']:.4f} f1_macro={m_clf['f1_macro']:.4f}", flush=True)

    print("training LaRank on fine-tuned embeddings...", flush=True)
    solver = fit_larank(Xtr, ytr, args.C, tau=args.tau, seed=args.seed, n_epochs=args.larank_epochs)
    pred = np.array([solver.predict(x) for x in Xte], dtype=int)
    m = multiclass_metrics(yte, pred, n_classes)
    rows.append(_row(tag, "larank", m, {"nsv": solver.get_nsv(), "n_epochs": args.larank_epochs}))
    print(f"  larank: acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} nsv={solver.get_nsv()}", flush=True)

    for name in BASELINE_NAMES:
        bl = make_baseline(name, C=args.C, seed=args.seed).fit(Xtr, ytr)
        pred = bl.predict(Xte)
        m = multiclass_metrics(yte, pred, n_classes)
        rows.append(_row(tag, name, m, {"nsv": "-", "n_epochs": "-"}))
        print(f"  {name}: acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f}", flush=True)

    out_df = pd.DataFrame(rows)
    safe_holdout = holdout_tag.replace(" ", "_") if holdout_tag != "-" else "na"
    run_tag = f"bertft_{args.split}_{safe_holdout}_seed{args.seed}"
    run_dir = Path(args.output_dir) / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(run_dir / "results.csv", index=False)
    print(f"\nwrote {run_dir / 'results.csv'}", flush=True)


if __name__ == "__main__":
    main()
