"""Run a bounded, resumable Optuna study using only grouped internal validation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import optuna
import torch

from inference import fingerprint
from train import fit


def parameters(trial):
    loss = trial.suggest_categorical("loss", ["ce", "kl", "js", "joint"])
    weight = 0.
    if loss == "joint":
        weight = trial.suggest_categorical("joint_supervision_weight", [0.25, 0.5, 0.75])
    elif loss != "ce":
        weight = trial.suggest_float("consistency_weight", 0.025, 0.4, log=True)
    pair_batch_size = trial.suggest_categorical("pair_batch_size", [1, 2, 4, 8])
    effective_size = trial.suggest_categorical("effective_pair_batch", [4, 8, 16])
    return {
        "learning_rate": trial.suggest_float("learning_rate", 5e-6, 4e-5, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.005, 0.12, log=True),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", [0.06, 0.10, 0.15]),
        "scheduler": trial.suggest_categorical("scheduler", ["linear", "cosine"]),
        "classifier_dropout": trial.suggest_categorical("classifier_dropout", [0.1, 0.2, 0.3]),
        "max_length": trial.suggest_categorical("max_length", [96, 128, 192]),
        "pair_batch_size": pair_batch_size,
        "accumulate": max(1, effective_size // pair_batch_size),
        "negative_weight": trial.suggest_float("negative_weight", 0.8, 1.8),
        "divergence": "kl" if loss == "ce" else loss,
        "kl_weight": weight,
        "ramp_epochs": trial.suggest_categorical("ramp_epochs", [0, 1, 2]) if weight else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "validation", "organizer", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", default="FacebookAI/roberta-base")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--trials", type=int, default=12, help="Total trial budget, including restarts")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--selection-decoder", choices=["independent", "joint"], default="joint")
    parser.add_argument("--scorer-python", default=sys.executable)
    parser.add_argument("--freeze-bottom-layers", type=int, default=0)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--fixed-padding", action="store_true")
    parser.add_argument("--smoke-batches", type=int, default=0)
    args = parser.parse_args()
    if min(args.trials, args.epochs, args.threads, args.eval_batch_size) < 1 or min(args.smoke_batches, args.freeze_bottom_layers) < 0:
        parser.error("Invalid trial budget, batch count or thread count")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    configuration = {k: v for k, v in vars(args).items() if k not in {"output", "trials"}}
    configuration["dataset_sha256"] = [fingerprint(args.fit), fingerprint(args.validation)]
    # A separate namespace prevents silently reusing incompatible observations.
    digest = hashlib.sha256(json.dumps(configuration, sort_keys=True, default=str).encode()).hexdigest()
    study = optuna.create_study(
        study_name=digest, storage=f"sqlite:///{args.output.resolve() / 'study.sqlite3'}",
        direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2),
    )
    if not study.trials:
        for loss in ("ce", "kl"):
            initial = {"loss": loss, "learning_rate": 1e-5, "weight_decay": 0.05,
                       "warmup_ratio": 0.1, "scheduler": "linear", "classifier_dropout": 0.2,
                       "max_length": 128, "pair_batch_size": 1, "effective_pair_batch": 4, "negative_weight": 1.0}
            if loss == "kl":
                initial.update(consistency_weight=0.1, ramp_epochs=0)
            study.enqueue_trial(initial)

    def objective(trial):
        candidate = parameters(trial)
        trial.set_user_attr("training_parameters", candidate)
        run = args.output / f"{digest[:12]}-trial-{trial.number:03d}"
        run.mkdir()
        settings = argparse.Namespace(**{**vars(args), **candidate, "output": run,
                                         "patience": 3, "metrics_only": True})

        def report(epoch):
            trial.report(epoch["weighted_f1"], step=epoch["epoch"])
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            return fit(settings, report)
        except optuna.TrialPruned:
            raise
        except torch.cuda.OutOfMemoryError as error:
            (run / "errors.txt").write_text(f"{type(error).__name__}: {error}\n")
            trial.set_user_attr("failure", "cuda_out_of_memory")
            raise
        finally:
            if args.device == "cuda":
                torch.cuda.empty_cache()
            elif args.device == "mps":
                torch.mps.empty_cache()

    waiting = optuna.trial.TrialState.WAITING
    used = sum(trial.state != waiting for trial in study.trials)
    study.optimize(objective, n_trials=max(0, args.trials - used),
                   catch=(torch.cuda.OutOfMemoryError,))
    study.trials_dataframe().to_csv(args.output / f"{digest[:12]}-trials.csv", index=False)
    if any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
        winner = study.best_trial
        summary = {"trial": winner.number, "holdout_weighted_f1": winner.value,
                   "parameters": winner.user_attrs["training_parameters"],
                   "configuration": configuration}
        (args.output / f"{digest[:12]}-best.json").write_text(
            json.dumps(summary, default=str, indent=2))


if __name__ == "__main__":
    main()
