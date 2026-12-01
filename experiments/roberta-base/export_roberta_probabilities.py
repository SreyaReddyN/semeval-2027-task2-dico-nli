"""Export four-class probabilities and evaluate reversible-pair decoding for DiCo-NLI.

No training occurs. Use saved `best_model` folders from both RoBERTa runs.
Run from experiments/roberta-base so the existing metrics.py is importable.

Example:
  python export_roberta_probabilities.py \
    --dev-csv data/dev_preprocessed.csv \
    --standard-model /path/to/standard/best_model \
    --reversal-model /path/to/reversal/best_model \
    --output-dir /path/to/inference_results --device mps

IMPORTANT: The joint decoder uses only the inputs' pair_id/group structure and
prediction probabilities; no gold label is accessed during decoding.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from metrics import LABELS, L2I, REV, score_predictions

PROB_COLS = ["prob_equivalence", "prob_forward", "prob_backward", "prob_negative"]


class TextPairs(Dataset):
    def __init__(self, data, tokenizer, max_length):
        self.data = data.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        return self.tokenizer(str(item.text1), str(item.text2), truncation=True, max_length=self.max_length)


def predict_probs(model_path, data, device, batch_size, max_length):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    mapping = model.config.label2id
    if set(mapping) != set(LABELS) or set(mapping.values()) != set(range(4)):
        raise ValueError(f"Unexpected checkpoint label mapping {mapping}; expected {LABELS}")
    reorder = [int(mapping[label]) for label in LABELS]
    loader = DataLoader(TextPairs(data, tokenizer, max_length), batch_size=batch_size,
                        collate_fn=DataCollatorWithPadding(tokenizer), shuffle=False)
    model.to(device).eval()
    arrays = []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            arrays.append(logits.float().softmax(-1)[:, reorder].cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    probabilities = np.vstack(arrays)
    assert probabilities.shape == (len(data), 4)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    return probabilities


def joint_decode(data, probabilities):
    """Use both ordered examples to choose the most likely compatible labels.

    A pair is decoded as a reversible pair based solely on two rows sharing the
    same pair_id and with reversed texts. A singleton is classified independently.
    The four-class score includes NEGATIVE_OTHER as a self-reversing candidate.
    Does NOT inspect gold labels or use gold to select which pairs to decode.
    """
    predictions = probabilities.argmax(axis=1)
    for _, group in data.groupby("pair_id", sort=False):
        if len(group) == 1:
            continue
        if len(group) != 2:
            raise ValueError("Unexpected group size; check pair_id in inference inputs")
        ia, ib = group.index.to_list()
        a, b = data.loc[ia], data.loc[ib]
        if str(a.text1) != str(b.text2) or str(a.text2) != str(b.text1):
            raise ValueError(f"Pair {a.pair_id} is not a text reversal")
        score = np.log(np.clip(probabilities[ia], 1e-12, 1)) + np.log(
            np.clip(probabilities[ib, REV], 1e-12, 1))
        cls = int(score.argmax())
        predictions[ia], predictions[ib] = cls, REV[cls]
    return predictions


def save_prediction(data, probs, labels, destination):
    result = pd.DataFrame({"instance_id": data.instance_id.astype(str),
                           "predicted_label": [LABELS[int(i)] for i in labels],
                           "confidence": probs[np.arange(len(labels)), labels]})
    for index, name in enumerate(PROB_COLS):
        result[name] = probs[:, index]
    result.to_csv(destination / "detailed_predictions.csv", index=False)
    result[["instance_id", "predicted_label"]].rename(columns={"predicted_label": "label"}).to_csv(
        destination / "official_predictions.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-csv", type=Path, required=True)
    parser.add_argument("--standard-model", type=Path, required=True)
    parser.add_argument("--reversal-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    if args.eval_batch_size < 1 or args.max_length < 8:
        parser.error("Invalid batch size or max length")
    device_name = ("cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    device = torch.device(device_name)
    data = pd.read_csv(args.dev_csv).reset_index(drop=True)
    needed = {"instance_id", "pair_id", "text1", "text2"}
    if not needed.issubset(data.columns):
        raise ValueError(f"Missing dataset columns: {sorted(needed - set(data.columns))}")
    if data.instance_id.duplicated().any() or data[list(needed)].isna().any().any():
        raise ValueError("Duplicate instance ID or missing required values")
    if len(data) == 0:
        raise ValueError("Empty input dataset")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    all_probs = {}
    print("Device:", device, "Examples:", len(data))
    for mode, directory in [("standard", args.standard_model), ("reversal", args.reversal_model)]:
        if not (directory / "config.json").exists():
            raise FileNotFoundError(f"Missing model checkpoint: {directory}")
        probabilities = predict_probs(directory, data, device, args.eval_batch_size, args.max_length)
        all_probs[mode] = probabilities
    all_probs["ensemble_equal"] = (all_probs["standard"] + all_probs["reversal"]) / 2
    for model_name, probs in all_probs.items():
        for decoder_name, pred in [("independent", probs.argmax(axis=1)),
                                   ("joint_reversal", joint_decode(data, probs))]:
            run_name = f"{model_name}__{decoder_name}"
            folder = out / run_name
            folder.mkdir(exist_ok=True)
            prediction_df = save_prediction(data, probs, pred, folder)
            if "label" in data.columns:
                gold = data[["instance_id", "pair_id", "label"]]
                metrics, errors = score_predictions(gold, prediction_df[["instance_id", "predicted_label"]].rename(
                    columns={"predicted_label": "label"}))
                scores.append({"method": run_name, **metrics})
                (folder / "errors.json").write_text(json.dumps(errors, indent=2))
            print("Saved:", folder)
    if scores:
        metrics_df = pd.DataFrame(scores)
        metrics_df.to_csv(out / "comparison_metrics.csv", index=False)
        print("\nDevelopment metrics (not test performance):")
        print(metrics_df[["method", "weighted_f1", "soft_cons", "hard_cons"]].to_string(index=False))
        print("Comparison:", out / "comparison_metrics.csv")
    print("\nNote: joint decoding chooses symmetric predictions; it need not improve Weighted F1.")


if __name__ == "__main__":
    main()
