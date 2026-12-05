"""Fit a CPU diagnostic that combines directional lexical features with frozen MiniLM."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from inference import LABELS, export, manifest, read_text
from lexical import PAIR_FEATURES, add_pair_features
from prepare import audit_frame, text_keys

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@torch.inference_mode()
def embeddings(frames, model_id, revision):
    texts = sorted({text for frame in frames for column in ("text1", "text2") for text in frame[column]})
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).eval()
    vectors = []
    for start in range(0, len(texts), 64):
        tokens = tokenizer(texts[start:start + 64], padding=True, truncation=True,
                           max_length=128, return_tensors="pt")
        hidden = model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        vectors.append(torch.nn.functional.normalize(pooled).numpy())
    return dict(zip(texts, np.concatenate(vectors)))


@torch.inference_mode()
def nli_outputs(frames, model_id, revision):
    pairs = {(a, b) for frame in frames for a, b in zip(frame.text1, frame.text2)}
    pairs |= {(b, a) for a, b in pairs}
    pairs = sorted(pairs, key=lambda pair: (sum(map(len, pair)), pair))
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).eval()
    names = {label.casefold(): int(index) for index, label in model.config.id2label.items()}
    if set(names) != {"entailment", "neutral", "contradiction"} or set(names.values()) != {0, 1, 2}:
        raise ValueError(f"Unexpected NLI checkpoint mapping: {names}")
    order = [names[key] for key in ("entailment", "neutral", "contradiction")]
    outputs = []
    for start in range(0, len(pairs), 16):
        a, b = zip(*pairs[start:start + 16])
        tokens = tokenizer(list(a), list(b), padding=True, truncation=True,
                           max_length=128, return_tensors="pt")
        logits = model(**tokens).logits[:, order]
        outputs.append(logits.softmax(-1).numpy())
    return dict(zip(pairs, np.concatenate(outputs)))


def enrich(frame, vectors, nli):
    a = np.stack([vectors[s] for s in frame.text1])
    b = np.stack([vectors[s] for s in frame.text2])
    values = np.column_stack([(a * b).sum(1), a - b, abs(a - b), a * b])
    if nli is not None:
        pairs = list(zip(frame.text1, frame.text2))
        forward = np.stack([nli[a, b] for a, b in pairs])
        reverse = np.stack([nli[b, a] for a, b in pairs])
        values = np.column_stack([values, forward, reverse, forward - reverse])
    names = [f"semantic_{i}" for i in range(values.shape[1])]
    derived = pd.DataFrame(values, columns=names, index=frame.index)
    return pd.concat([add_pair_features(frame), derived], axis=1), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--nli-model")
    parser.add_argument("--nli-revision", default="6f5cf0a2b59cabb106aca4c287eed12e357e90eb")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--c", type=float, nargs="+", default=[0.1, 1., 10.])
    args = parser.parse_args()
    if (args.threads < 1 or len(set(args.c)) != len(args.c)
            or any(not np.isfinite(c) or c <= 0 for c in args.c)):
        parser.error("Specify positive threads and unique, finite positive C values")
    torch.set_num_threads(args.threads)
    fit, evaluation = audit_frame(args.fit), read_text(args.evaluation)
    if (set(fit.instance_id) & set(evaluation.instance_id)
            or set(fit.pair_id) & set(evaluation.pair_id)
            or set(text_keys(fit)) & set(text_keys(evaluation))):
        raise ValueError("Training and evaluation overlap")
    args.output.mkdir(parents=True)
    metadata = manifest(args, ["torch", "transformers", "scikit-learn", "joblib"],
                        [args.fit, args.evaluation])
    (args.output / "manifest.json").write_text(json.dumps(metadata, default=str, indent=2))
    vectors = embeddings([fit, evaluation], args.model, args.revision)
    nli = nli_outputs([fit, evaluation], args.nli_model, args.nli_revision) if args.nli_model else None
    fit, names = enrich(fit, vectors, nli)
    evaluation, _ = enrich(evaluation, vectors, nli)
    for c in args.c:
        target = args.output / f"c-{c:g}"
        target.mkdir()
        features = ColumnTransformer([
            (column, TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2), column)
            for column in ["text1", "text2"]
        ] + [("pair", StandardScaler(), PAIR_FEATURES),
             ("semantic", "passthrough", names)], sparse_threshold=1.)
        model = make_pipeline(features, LogisticRegression(C=c, max_iter=500))
        model.fit(fit, fit.label)
        reorder = [list(model.classes_).index(label) for label in LABELS]
        export(evaluation, model.predict_proba(evaluation)[:, reorder], target)
        dump(model, target / "model.joblib")


if __name__ == "__main__":
    main()
