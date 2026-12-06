#!/usr/bin/env python3
"""Train DeBERTa models for SemEval 2027 Task 2 (DiCo-NLI).

Every run saves a small results folder (no model weights by default):
    config.json, history.csv, probs.json, val_reference.csv, scores.json, done.json
probs.json holds the model's probabilities for each val/dev item in both
directions, so bidirectional decoding, the NEGATIVE_OTHER threshold and seed
ensembles are all done afterwards by analyze.py, without a GPU.

Finished runs are skipped, so after a Colab disconnect just run the same command again.

Examples:
    python train.py --list
    python train.py --smoke
    python train.py --exp base --seeds 42 --out /content/drive/MyDrive/dico_runs
    python train.py --exp base base_s2_cejs base_s2_ce base_s2_cejs_noflip base_s2_ce_noflip --seeds 42
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import json
import platform
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import dico_data as dd

# ------------------------------------------------------------------ experiments
BASE = dict(
    model="microsoft/deberta-v3-base",
    lr=2e-5, batch_size=16, epochs=8, patience=3,
    max_length=64,  # phrases average ~3 words (max 15), so 64 tokens is plenty
    weight_decay=0.01, warmup=0.06,
    stage2=None,
    description="",
)
STAGE2 = dict(lr=5e-6, pair_batch_size=8, epochs=6, patience=3, lam_start=0.1, lam_end=0.5, neg_flip=True)


def experiment(description: str, stage2: dict | None = None, **overrides) -> dict:
    config = copy.deepcopy(BASE)
    config.update(overrides, description=description)
    if stage2 is not None:
        config["stage2"] = {**STAGE2, **stage2}
    return config


EXPERIMENTS = {
    # A. Baseline and the Stage 2 study, redone as a 2x2:
    #    (consistency loss: JS vs none) x (synthetic flipped NEGATIVE_OTHER copies: yes vs no).
    #    All four start from the same Stage 1 model as `base` (cached), so run them together.
    "base": experiment("DeBERTa-v3-base, Stage 1 only (plain cross-entropy)"),
    "base_s2_cejs": experiment("Stage 2 CE+JS, synthetic NEG flips (teammate's original setup)", stage2={}),
    "base_s2_ce": experiment("Stage 2 CE only, synthetic NEG flips (control)", stage2=dict(lam_start=0.0, lam_end=0.0)),
    "base_s2_cejs_noflip": experiment("Stage 2 CE+JS, no synthetic NEG flips", stage2=dict(neg_flip=False)),
    "base_s2_ce_noflip": experiment("Stage 2 CE only, no synthetic NEG flips",
                                    stage2=dict(lam_start=0.0, lam_end=0.0, neg_flip=False)),
    # B. Stronger starting checkpoints (already trained on MNLI-style NLI data).
    "mnli_base": experiment("DeBERTa-v3-base already fine-tuned on MNLI/FEVER/ANLI, Stage 1 only",
                            model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"),
    "large": experiment("DeBERTa-v3-large, Stage 1 only", model="microsoft/deberta-v3-large", lr=8e-6, epochs=6),
    "mnli_large": experiment("DeBERTa-v3-large already fine-tuned on MNLI/FEVER/ANLI/LING/WANLI, Stage 1 only",
                             model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", lr=8e-6, epochs=6),
    # C. Other tracks (use with --track 2, 3 or 4).
    "mdeberta": experiment("mDeBERTa-v3-base (multilingual), Stage 1 only", model="microsoft/mdeberta-v3-base"),
}


# ------------------------------------------------------------------------ utils
def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    # fp16 mixed precision only on NVIDIA GPUs (Colab T4); full precision elsewhere.
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


def write_history(path: Path, history: list[dict]) -> None:
    fields = []
    for row in history:
        fields += [key for key in row if key not in fields]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def load_tokenizer(name: str):
    try:
        return AutoTokenizer.from_pretrained(name, use_fast=False)
    except Exception as error:  # some checkpoints ship only a fast tokenizer
        print(f"Slow tokenizer unavailable ({error}); using the fast one.")
        return AutoTokenizer.from_pretrained(name)


def encode(tokenizer, firsts, seconds, max_length):
    return tokenizer(firsts, seconds, padding=True, truncation=True, max_length=max_length, return_tensors="pt")


def labels_tensor(rows):
    return torch.tensor([dd.LABEL2ID[row["label"]] for row in rows], dtype=torch.long)


def single_collate(tokenizer, max_length):
    def collate(rows):
        enc = encode(tokenizer, [r["text1"] for r in rows], [r["text2"] for r in rows], max_length)
        return enc, labels_tensor(rows)
    return collate


def pair_collate(tokenizer, max_length):
    def collate(pairs):
        firsts = [pair[0] for pair in pairs]
        has_partner = [i for i, pair in enumerate(pairs) if pair[1] is not None]
        partners = [pairs[i][1] for i in has_partner]
        enc_ab = encode(tokenizer, [r["text1"] for r in firsts], [r["text2"] for r in firsts], max_length)
        enc_ba = (encode(tokenizer, [r["text1"] for r in partners], [r["text2"] for r in partners], max_length)
                  if partners else None)
        return enc_ab, labels_tensor(firsts), enc_ba, labels_tensor(partners), torch.tensor(has_partner, dtype=torch.long)
    return collate


@torch.inference_mode()
def predict_probs(model, tokenizer, rows, device, max_length, swap=False, batch_size=64):
    """Softmax probabilities for (text1, text2), or for (text2, text1) when swap=True."""
    model.eval()
    probs = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        firsts, seconds = [r["text1"] for r in chunk], [r["text2"] for r in chunk]
        if swap:
            firsts, seconds = seconds, firsts
        enc = encode(tokenizer, firsts, seconds, max_length).to(device)
        with autocast(device):
            logits = model(**enc).logits
        probs.extend(F.softmax(logits.float(), dim=-1).cpu().tolist())
    return probs


def js_reversal(logits_ab, logits_ba):
    """Jensen-Shannon divergence between P(.|A,B) and the label-reversed P(.|B,A)."""
    p = F.softmax(logits_ab.float(), dim=-1)
    q = F.softmax(logits_ba.float(), dim=-1)[:, dd.REVERSE_INDEX]
    m = (p + q) / 2
    eps = 1e-8
    kl_p = (p * (p.clamp_min(eps).log() - m.clamp_min(eps).log())).sum(-1)
    kl_q = (q * (q.clamp_min(eps).log() - m.clamp_min(eps).log())).sum(-1)
    return (0.5 * (kl_p + kl_q)).mean()


# --------------------------------------------------------------------- training
def train_loop(model, loader, *, epochs, lr, weight_decay, warmup, patience, loss_fn, evaluate, device, stage):
    """Generic loop: AdamW + linear warmup/decay, early stopping on val weighted F1.

    Keeps the best weights in memory and loads them back before returning.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * warmup), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_f1, best_state, best_epoch, bad, step = -1.0, None, 0, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        sums, batches, started = defaultdict(float), 0, time.time()
        for batch in tqdm(loader, desc=f"{stage} epoch {epoch}/{epochs}", leave=False, mininterval=5):
            progress = step / max(1, total_steps - 1)
            with autocast(device):
                loss, parts = loss_fn(model, batch, progress)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            batches += 1
            for key, value in parts.items():
                sums[key] += value
        val = evaluate(model)
        row = dict(stage=stage, epoch=epoch, seconds=round(time.time() - started, 1),
                   **{f"train_{k}": round(v / max(1, batches), 6) for k, v in sums.items()},
                   **{f"val_{k}": round(v, 6) for k, v in val.items()})
        history.append(row)
        print(f"  {stage} epoch {epoch}: val wF1 {val['weighted_f1']:.4f}  SoftCons {val['soft_cons']:.4f}  "
              f"HardCons {val['hard_cons']:.4f}  ({row['seconds']}s)")
        if val["weighted_f1"] > best_f1 + 1e-6:
            best_f1, best_epoch, bad = val["weighted_f1"], epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"  {stage}: early stopping")
                break
    model.load_state_dict(best_state)
    print(f"  {stage}: best epoch {best_epoch} (val wF1 {best_f1:.4f})")
    return history, best_epoch, best_f1


def ce_loss(device):
    def loss_fn(model, batch, progress):
        enc, labels = batch
        logits = model(**enc.to(device)).logits.float()
        loss = F.cross_entropy(logits, labels.to(device))
        return loss, {"ce": loss.item()}
    return loss_fn


def pair_loss(device, lam_start, lam_end):
    def loss_fn(model, batch, progress):
        enc_ab, labels_ab, enc_ba, labels_ba, has_partner = batch
        lam = lam_start + (lam_end - lam_start) * progress
        logits_ab = model(**enc_ab.to(device)).logits.float()
        labels_ab = labels_ab.to(device)
        if enc_ba is None:
            ce = F.cross_entropy(logits_ab, labels_ab)
            js = torch.zeros((), device=device)
        else:
            logits_ba = model(**enc_ba.to(device)).logits.float()
            # Mean over every sequence in the batch; equals 0.5*(CE_AB + CE_BA) when all pairs are complete.
            ce = F.cross_entropy(torch.cat([logits_ab, logits_ba]), torch.cat([labels_ab, labels_ba.to(device)]))
            js = js_reversal(logits_ab[has_partner.to(device)], logits_ba)
        loss = ce + lam * js if lam > 0 else ce
        return loss, {"ce": ce.item(), "js": js.item(), "lambda": lam}
    return loss_fn


def stage1_cache_key(config: dict, track: int, seed: int) -> str:
    keys = ["model", "lr", "batch_size", "epochs", "patience", "max_length", "weight_decay", "warmup"]
    payload = {k: config[k] for k in keys} | dict(track=track, seed=seed, split_seed=dd.SPLIT_SEED,
                                                  val_fraction=dd.VAL_FRACTION)
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]


def checkpoint_is_valid(folder: Path) -> bool:
    weights = list(folder.glob("*.safetensors")) + list(folder.glob("pytorch_model*.bin"))
    return ((folder / "complete.json").is_file() and (folder / "config.json").is_file()
            and bool(weights) and all(w.stat().st_size > 1_000_000 for w in weights))


# -------------------------------------------------------------------------- run
def run_experiment(name: str, seed: int, args) -> None:
    config = copy.deepcopy(EXPERIMENTS[name])
    run_name = f"{'_smoke_' if args.smoke else ''}{name}__t{args.track}__s{seed}"
    run_dir = Path(args.out) / run_name
    if (run_dir / "done.json").is_file() and not (args.force or args.smoke):
        print(f"[skip] {run_name} already finished ({run_dir})")
        return
    if run_dir.exists():
        shutil.rmtree(run_dir)  # unfinished leftovers from an interrupted run
    run_dir.mkdir(parents=True)
    started = time.time()
    device = pick_device()
    print(f"\n=== {run_name}: {config['description']}\n    device {device}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''}, output {run_dir}")

    repo = dd.ensure_official_repo(args.repo)
    train_rows, dev_rows, dev_reference = dd.load_track(repo, args.track)
    fit_rows, val_rows = dd.split_train_val(train_rows)
    if args.smoke:
        fit_rows = random.Random(0).sample(fit_rows, 160)
        config["epochs"] = 1
        if config["stage2"]:
            config["stage2"]["epochs"] = 1
    val_reference = dd.write_reference(val_rows, run_dir / "val_reference.csv")
    print(f"    train {len(fit_rows)} rows, val (held out from train) {len(val_rows)}, dev (our test) {len(dev_rows)}")

    def evaluate(model):
        probs = predict_probs(model, tokenizer, val_rows, device, config["max_length"])
        preds = dd.predict_labels({"ids": [r["instance_id"] for r in val_rows], "ab": probs, "ba": probs}, "single")
        return dd.official_score(val_reference, preds, repo)

    seed_everything(seed)
    tokenizer = load_tokenizer(config["model"])
    history: list[dict] = []
    info: dict = {}

    # ---- Stage 1: plain cross-entropy (cached so Stage 2 experiments share one Stage 1 model)
    cache_dir = Path(args.cache) / f"stage1_{config['model'].replace('/', '__')}_{stage1_cache_key(config, args.track, seed)}"
    if not args.smoke and checkpoint_is_valid(cache_dir):
        print(f"    Stage 1: reusing cached model {cache_dir}")
        model = AutoModelForSequenceClassification.from_pretrained(str(cache_dir)).to(device)
        cached = json.loads((cache_dir / "complete.json").read_text())
        history += cached["history"]
        info["stage1"] = dict(cached["info"], reused_cache=str(cache_dir))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            config["model"], num_labels=len(dd.LABELS), id2label=dd.ID2LABEL, label2id=dd.LABEL2ID,
            ignore_mismatched_sizes=True,  # NLI checkpoints have a 3-label head; it is replaced by a new 4-label head
        ).to(device)
        loader = DataLoader(fit_rows, batch_size=config["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed),
                            collate_fn=single_collate(tokenizer, config["max_length"]))
        stage_history, best_epoch, best_f1 = train_loop(
            model, loader, epochs=config["epochs"], lr=config["lr"], weight_decay=config["weight_decay"],
            warmup=config["warmup"], patience=config["patience"], loss_fn=ce_loss(device), evaluate=evaluate,
            device=device, stage="stage1")
        history += stage_history
        info["stage1"] = dict(best_epoch=best_epoch, best_val_weighted_f1=best_f1, cache=str(cache_dir))
        if not args.smoke:
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            model.save_pretrained(cache_dir)
            tokenizer.save_pretrained(cache_dir)
            write_json(cache_dir / "complete.json", {"history": stage_history, "info": info["stage1"]})
            if not checkpoint_is_valid(cache_dir):
                print(f"    WARNING: Stage 1 cache at {cache_dir} looks broken; it will be retrained next time.")

    # ---- Stage 2 (optional): train on (A,B)+(B,A) pairs, optionally with the JS consistency loss
    if config["stage2"]:
        s2 = config["stage2"]
        seed_everything(seed)
        pairs, pair_counts = dd.build_reversal_pairs(fit_rows, neg_flip=s2["neg_flip"])
        print(f"    Stage 2 pairs: {pair_counts}")
        loader = DataLoader(pairs, batch_size=s2["pair_batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed),
                            collate_fn=pair_collate(tokenizer, config["max_length"]))
        stage_history, best_epoch, best_f1 = train_loop(
            model, loader, epochs=s2["epochs"], lr=s2["lr"], weight_decay=config["weight_decay"],
            warmup=config["warmup"], patience=s2["patience"], loss_fn=pair_loss(device, s2["lam_start"], s2["lam_end"]),
            evaluate=evaluate, device=device, stage="stage2")
        history += stage_history
        info["stage2"] = dict(best_epoch=best_epoch, best_val_weighted_f1=best_f1, pair_counts=pair_counts)

    # ---- Save probabilities for both directions on val and dev
    probs = {}
    for split, rows in (("val", val_rows), ("dev", dev_rows)):
        probs[split] = {
            "ids": [r["instance_id"] for r in rows],
            "ab": [[round(x, 6) for x in p] for p in predict_probs(model, tokenizer, rows, device, config["max_length"])],
            "ba": [[round(x, 6) for x in p] for p in predict_probs(model, tokenizer, rows, device, config["max_length"], swap=True)],
        }
    write_json(run_dir / "probs.json", probs)

    # ---- Quick official scores (analyze.py adds the NEG threshold and ensembles)
    scores = {}
    for split, reference in (("val", val_reference), ("dev", dev_reference)):
        for method in ("single", "bidir"):
            preds = dd.predict_labels(probs[split], method)
            out_dir = run_dir / "official" / f"{split}_{method}" if split == "dev" else None
            scores[f"{split}_{method}"] = dd.official_score(reference, preds, repo, out_dir)
    write_json(run_dir / "scores.json", scores)
    write_history(run_dir / "history.csv", history)

    if args.save_model:
        model.save_pretrained(run_dir / "model")
        tokenizer.save_pretrained(run_dir / "model")

    minutes = round((time.time() - started) / 60, 1)
    write_json(run_dir / "config.json", dict(
        experiment=name, seed=seed, track=args.track, smoke=args.smoke, **config, info=info,
        split=dict(seed=dd.SPLIT_SEED, val_fraction=dd.VAL_FRACTION, fit_rows=len(fit_rows), val_rows=len(val_rows)),
        environment=dict(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                         python=platform.python_version(), torch=torch.__version__,
                         transformers=transformers.__version__),
        minutes=minutes))
    write_json(run_dir / "done.json", dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=minutes))

    print(f"    Results for {run_name} ({minutes} min):")
    print(f"    {'':12s} {'wF1':>7s} {'SoftCons':>9s} {'HardCons':>9s}")
    for key, value in scores.items():
        print(f"    {key:12s} {value['weighted_f1']:7.4f} {value['soft_cons']:9.4f} {value['hard_cons']:9.4f}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", nargs="+", default=["base"], help="experiment name(s); see --list")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--track", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--out", default="runs", help="where result folders go (use a Google Drive path on Colab)")
    parser.add_argument("--cache", default="_cache", help="where Stage 1 models are cached (local disk is fine)")
    parser.add_argument("--repo", default=str(dd.DEFAULT_REPO_DIR), help="official task repository (cloned if missing)")
    parser.add_argument("--force", action="store_true", help="re-run experiments that already finished")
    parser.add_argument("--save-model", action="store_true", help="also save final weights (~0.7 GB base, ~1.7 GB large)")
    parser.add_argument("--smoke", action="store_true", help="2-minute pipeline check: 160 rows, 1 epoch per stage")
    parser.add_argument("--list", action="store_true", help="list experiments and exit")
    args = parser.parse_args()

    if args.list:
        for name, config in EXPERIMENTS.items():
            print(f"{name:22s} {config['description']}")
        return
    if args.smoke:
        args.exp = ["base_s2_cejs"]  # covers Stage 1, Stage 2, inference and scoring
        args.seeds = [0]
    unknown = [name for name in args.exp if name not in EXPERIMENTS]
    if unknown:
        sys.exit(f"Unknown experiment(s) {unknown}. Use --list.")
    for name in args.exp:
        for seed in args.seeds:
            run_experiment(name, seed, args)


if __name__ == "__main__":
    main()
