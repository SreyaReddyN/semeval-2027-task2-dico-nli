"""Matched paired-CE and reversal-KL ablations on a train-derived holdout."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from inference import export, manifest
from prepare import audit_frame, text_keys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roberta_kl"))
from train_roberta_kl import (I2L, L2I, PairDataset, amp_context, calculate_loss,
                              collator, evaluate, seed_everything)


def score(args, predictions, output):
    subprocess.run(
        [args.scorer_python, "-m", "evaluation_functions", "--gold", str(args.validation),
         "--predictions", str(predictions), "--output-dir", str(output)],
        env={**os.environ, "PYTHONPATH": str(args.organizer.resolve())},
        stdout=subprocess.DEVNULL, check=True,
    )
    return json.loads((output / "scores.json").read_text())


def fit(args):
    fit_data, validation = audit_frame(args.fit), audit_frame(args.validation)
    if (set(fit_data.pair_id) & set(validation.pair_id)
            or set(fit_data.instance_id) & set(validation.instance_id)
            or set(text_keys(fit_data)) & set(text_keys(validation))):
        raise ValueError("Training and validation overlap")
    for frame in (fit_data, validation):
        frame["labels"] = frame.label.map(L2I)
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    provenance = manifest(args, ["torch", "transformers", "pandas", "numpy", "scikit-learn"],
                          [args.fit, args.validation])
    provenance["organizer_commit"] = subprocess.check_output(
        ["git", "-C", str(args.organizer), "rev-parse", "HEAD"], text=True).strip()
    (args.output / "manifest.json").write_text(json.dumps(provenance, default=str, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, num_labels=4,
                                        label2id=L2I, id2label=I2L)
    config.classifier_dropout = 0.2
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, config=config, revision=args.revision, ignore_mismatched_sizes=True).to(device)
    dataset = PairDataset(fit_data, tokenizer, args.max_length)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=collator(tokenizer),
                        generator=torch.Generator().manual_seed(args.seed))
    batches = min(len(loader), args.smoke_batches or len(loader))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.05)
    steps = args.epochs * math.ceil(batches / args.accumulate)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    weights = torch.tensor([1., 1., 1., args.negative_weight], device=device)
    history, best, best_epoch = [], float("-inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = np.zeros(3)
        for i, batch in enumerate(loader):
            if i == batches:
                break
            xa = {k: v.to(device) for k, v in batch["a"].items()}
            xb = batch["b"]
            with amp_context(device):
                a = model(**xa).logits
                b = model(**{k: v.to(device) for k, v in xb.items()}).logits if xb else None
                losses = calculate_loss(a, b, batch["ya"], batch["yb"], batch["pos_indices"],
                                        weights, args.kl_weight)
            loss = losses[0]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, batch {i + 1}")
            window = min(args.accumulate, batches - i // args.accumulate * args.accumulate)
            scaler.scale(loss / window).backward()
            totals += [value.detach().item() for value in losses]
            if (i + 1) % args.accumulate == 0 or i + 1 == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        diagnostics, _, predictions, details = evaluate(
            model, validation, tokenizer, device, args.eval_batch_size, args.max_length)
        epoch_dir = args.output / f"epoch-{epoch:02d}"
        epoch_dir.mkdir()
        predictions.to_csv(epoch_dir / "independent.csv", index=False)
        official = score(args, epoch_dir / "independent.csv", epoch_dir / "independent_scores")
        record = {"epoch": epoch, "train_total_loss": totals[0] / batches,
                  "train_ce": totals[1] / batches, "train_kl": totals[2] / batches,
                  "validation_loss": diagnostics["dev_loss"],
                  **{key: official[key] for key in ("weighted_f1", "soft_cons", "hard_cons")},
                  "macro_f1": official["classification"]["macro_f1"],
                  "accuracy": official["classification"]["accuracy"]}
        history.append(record)
        print(json.dumps(record), flush=True)
        if record["weighted_f1"] > best:
            best, best_epoch = record["weighted_f1"], epoch
            checkpoint = epoch_dir / "checkpoint"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            export(validation, details[[f"prob_{label.lower()}" for label in I2L.values()]
                                      ].to_numpy(), epoch_dir)
            score(args, epoch_dir / "joint.csv", epoch_dir / "joint_scores")
            (args.output / "best_epoch.json").write_text(json.dumps(record, indent=2))
        (args.output / "history.json").write_text(json.dumps(history, indent=2))
        if epoch - best_epoch >= args.patience:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fit", "validation", "organizer", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--model", default="FacebookAI/roberta-base")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scorer-python", default=sys.executable)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--negative-weight", type=float, default=1.0)
    parser.add_argument("--smoke-batches", type=int, default=0)
    args = parser.parse_args()
    if (min(args.epochs, args.patience, args.threads, args.max_length, args.eval_batch_size,
            args.accumulate) < 1 or args.smoke_batches < 0
            or not all(math.isfinite(value) for value in
                       (args.learning_rate, args.kl_weight, args.negative_weight))
            or args.learning_rate <= 0 or args.kl_weight < 0 or args.negative_weight <= 0):
        parser.error("Invalid training hyperparameters")
    args.output.mkdir(parents=True)
    try:
        fit(args)
    except Exception as error:
        (args.output / "errors.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise


if __name__ == "__main__":
    main()
