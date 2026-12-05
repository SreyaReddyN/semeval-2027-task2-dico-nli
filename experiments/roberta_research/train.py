"""Matched paired-CE and reversal-KL ablations on a train-derived holdout."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_scheduler
from torch.nn import functional as F

from inference import export, manifest
from prepare import audit_frame, text_keys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "roberta_kl"))
from train_roberta_kl import (I2L, L2I, REV, PairDataset, amp_context, calculate_loss,
                              collator, evaluate, seed_everything)


def score(args, predictions, output):
    subprocess.run(
        [args.scorer_python, "-m", "evaluation_functions", "--gold", str(args.validation),
         "--predictions", str(predictions), "--output-dir", str(output)],
        env={**os.environ, "PYTHONPATH": str(args.organizer.resolve())},
        stdout=subprocess.DEVNULL, check=True,
    )
    return json.loads((output / "scores.json").read_text())


def reversal_loss(a, b, batch, weights, coefficient, divergence):
    if divergence == "kl" or b is None or coefficient == 0:
        _, ce, consistency = calculate_loss(
            a, b, batch["ya"], batch["yb"], batch["pos_indices"], weights, coefficient)
        consistency = consistency * (len(batch["pos_indices"]) / len(a))
        return ce + coefficient * consistency, ce, consistency
    _, ce, _ = calculate_loss(a, b, batch["ya"], batch["yb"], batch["pos_indices"],
                               weights, 0.)
    indices = batch["pos_indices"].to(a.device)
    original = a[indices].float()
    aligned = b[:, REV].float()
    if divergence == "joint":
        labels_a = batch["ya"].to(a.device)[indices]
        labels_b = batch["yb"].to(a.device)
        joint = (original + aligned) / 2
        joint_ce = F.cross_entropy(joint, labels_a, weight=weights, reduction="sum")
        directions = (F.cross_entropy(original, labels_a, weight=weights, reduction="sum")
                      + F.cross_entropy(b.float(), labels_b, weight=weights, reduction="sum")) / 2
        # Replace part of the paired CE with a loss on the joint decision.
        delta = (joint_ce - directions) / len(a)
        return ce + coefficient * delta, ce, joint_ce / len(a)
    p = original.log_softmax(-1)
    q = aligned.log_softmax(-1)
    midpoint = torch.logaddexp(p, q) - math.log(2)
    js = (F.kl_div(midpoint, p, reduction="batchmean", log_target=True)
          + F.kl_div(midpoint, q, reduction="batchmean", log_target=True)) / 2
    js = js * (len(batch["pos_indices"]) / len(a))
    return ce + coefficient * js, ce, js


def fit(args, on_epoch=None):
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
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    provenance = manifest(args, ["torch", "transformers", "pandas", "numpy", "scikit-learn"],
                          [args.fit, args.validation])
    provenance["organizer_commit"] = subprocess.check_output(
        ["git", "-C", str(args.organizer), "rev-parse", "HEAD"], text=True).strip()
    (args.output / "manifest.json").write_text(json.dumps(provenance, default=str, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, num_labels=4,
                                        label2id=L2I, id2label=I2L)
    config.classifier_dropout = args.classifier_dropout
    # Different encoder families use different classification-head configuration keys.
    if config.model_type == "deberta-v2" or hasattr(config, "cls_dropout"):
        config.cls_dropout = args.classifier_dropout
    if hasattr(config, "classifier_dropout_prob"):
        config.classifier_dropout_prob = args.classifier_dropout
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, config=config, revision=args.revision, ignore_mismatched_sizes=True).to(device)
    if args.freeze_embeddings:
        model.get_input_embeddings().requires_grad_(False)
    if args.freeze_bottom_layers:
        encoder = getattr(model.base_model, "encoder", None)
        layers = getattr(encoder, "layer", None)
        if layers is None or not 0 < args.freeze_bottom_layers < len(layers):
            raise ValueError("Layer freezing requires an encoder with remaining trainable blocks")
        for layer in layers[:args.freeze_bottom_layers]:
            layer.requires_grad_(False)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    encode = partial(tokenizer, padding="max_length") if args.fixed_padding else tokenizer
    dataset = PairDataset(fit_data, encode, args.max_length)
    loader = DataLoader(dataset, batch_size=args.pair_batch_size, shuffle=True, collate_fn=collator(tokenizer),
                        generator=torch.Generator().manual_seed(args.seed))
    batches = min(len(loader), args.smoke_batches or len(loader))
    sampled_pairs = min(len(dataset), batches * args.pair_batch_size)
    trainable = (parameter for parameter in model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    steps = args.epochs * math.ceil(batches / args.accumulate)
    scheduler = get_scheduler(args.scheduler, optimizer, int(args.warmup_ratio * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    weights = torch.tensor([1., 1., 1., args.negative_weight], device=device)
    history, best, best_epoch = [], float("-inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = np.zeros(3)
        skipped_updates = 0
        coefficient = args.kl_weight
        if args.ramp_epochs:
            coefficient *= min(1., (epoch - 1) / args.ramp_epochs)
        for i, batch in enumerate(loader):
            if i == batches:
                break
            xa = {k: v.to(device) for k, v in batch["a"].items()}
            xb = batch["b"]
            with amp_context(device):
                a = model(**xa).logits
                b = model(**{k: v.to(device) for k, v in xb.items()}).logits if xb else None
                losses = reversal_loss(a, b, batch, weights, coefficient, args.divergence)
            loss = losses[0]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, batch {i + 1}")
            start = i // args.accumulate * args.accumulate * args.pair_batch_size
            window_pairs = min(args.accumulate * args.pair_batch_size, sampled_pairs - start)
            pairs = len(batch["ya"])
            scaler.scale(loss * (pairs / window_pairs)).backward()
            totals += np.array([value.detach().item() for value in losses]) * pairs
            if (i + 1) % args.accumulate == 0 or i + 1 == batches:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                if scaler.is_enabled() or torch.isfinite(norm):
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                    else:
                        skipped_updates += 1
                else:
                    skipped_updates += 1
                optimizer.zero_grad(set_to_none=True)
        diagnostics, _, _, details = evaluate(
            model, validation, tokenizer, device, args.eval_batch_size, args.max_length)
        epoch_dir = args.output / f"epoch-{epoch:02d}"
        epoch_dir.mkdir()
        probability_columns = [f"prob_{label.lower()}" for label in I2L.values()]
        export(validation, details[probability_columns].to_numpy(), epoch_dir)
        reports = {decoder: score(args, epoch_dir / f"{decoder}.csv",
                                   epoch_dir / f"{decoder}_scores")
                   for decoder in ("independent", "joint")}
        official = reports[args.selection_decoder]
        record = {"epoch": epoch, "train_total_loss": totals[0] / sampled_pairs,
                  "train_ce": totals[1] / sampled_pairs, "train_consistency": totals[2] / sampled_pairs,
                  "consistency_coefficient": coefficient,
                  "skipped_updates": skipped_updates,
                  "validation_loss": diagnostics["dev_loss"],
                  "selection_decoder": args.selection_decoder,
                  "independent_weighted_f1": reports["independent"]["weighted_f1"],
                  "joint_weighted_f1": reports["joint"]["weighted_f1"],
                  **{key: official[key] for key in ("weighted_f1", "soft_cons", "hard_cons")},
                  "macro_f1": official["classification"]["macro_f1"],
                  "accuracy": official["classification"]["accuracy"]}
        history.append(record)
        print(json.dumps(record), flush=True)
        if record["weighted_f1"] > best:
            best, best_epoch = record["weighted_f1"], epoch
            if not args.metrics_only:
                checkpoint = epoch_dir / "checkpoint"
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
            (args.output / "best_epoch.json").write_text(json.dumps(record, indent=2))
        (args.output / "history.json").write_text(json.dumps(history, indent=2))
        if on_epoch is not None:
            on_epoch(record)
        if epoch - best_epoch >= args.patience:
            break

    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fit", "validation", "organizer", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--model", default="FacebookAI/roberta-base")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--scorer-python", default=sys.executable)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--pair-batch-size", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--scheduler", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--classifier-dropout", type=float, default=0.2)
    parser.add_argument("--divergence", choices=["kl", "js", "joint"], default="kl")
    parser.add_argument("--ramp-epochs", type=int, default=0)
    parser.add_argument("--selection-decoder", choices=["independent", "joint"],
                        default="independent")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--freeze-bottom-layers", type=int, default=0)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--fixed-padding", action="store_true")
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--negative-weight", type=float, default=1.0)
    parser.add_argument("--smoke-batches", type=int, default=0)
    args = parser.parse_args()
    if (min(args.epochs, args.patience, args.threads, args.max_length, args.eval_batch_size,
            args.accumulate, args.pair_batch_size) < 1 or args.smoke_batches < 0
            or not all(math.isfinite(value) for value in
                       (args.learning_rate, args.kl_weight, args.negative_weight))
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not 0 <= args.warmup_ratio < 1 or not 0 <= args.classifier_dropout < 1
            or (args.divergence == "joint" and args.kl_weight > 1)
            or args.ramp_epochs < 0 or args.freeze_bottom_layers < 0 or args.learning_rate <= 0 or args.kl_weight < 0 or args.negative_weight <= 0):
        parser.error("Invalid training hyperparameters")
    args.output.mkdir(parents=True)
    try:
        fit(args)
    except Exception as error:
        (args.output / "errors.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise


if __name__ == "__main__":
    main()
