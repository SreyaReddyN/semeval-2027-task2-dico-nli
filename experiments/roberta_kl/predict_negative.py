"""Export canonical probabilities from either KL classifier without gold labels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoTokenizer

from metrics import I2L, L2I
from negative_objectives import load_classifier
from official_outputs import write_predictions
from train_roberta_kl import amp_context


@torch.inference_mode()
def predict(checkpoint, data, device, batch_size, max_length=None):
    config = AutoConfig.from_pretrained(checkpoint)
    if config.id2label != I2L or config.label2id != L2I:
        raise ValueError('Checkpoint probability order does not match DiCo-NLI labels')
    model = load_classifier(checkpoint, config).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    max_length = max_length or getattr(config, 'dico_max_length', 128)
    rows = []
    for start in range(0, len(data), batch_size):
        batch = data.iloc[start:start + batch_size]
        encoded = tokenizer(batch.text1.tolist(), batch.text2.tolist(), padding=True,
                            truncation=True, max_length=max_length, return_tensors='pt').to(device)
        with amp_context(device):
            logits = model(**encoded).logits
        rows.append(logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'input', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu', 'mps'], default='cuda')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-length', type=int)
    args = parser.parse_args()
    data = pd.read_csv(args.input, usecols=['instance_id', 'text1', 'text2'], dtype=str)
    if data.empty or data.isna().any().any() or data.instance_id.duplicated().any():
        parser.error('Inference input requires unique IDs and complete text')
    if args.batch_size < 1 or (args.max_length is not None and args.max_length < 1):
        parser.error('Batch size and maximum length must be positive')
    args.output.mkdir(parents=True)
    write_predictions(args.output, data.instance_id, predict(
        args.checkpoint, data, torch.device(args.device), args.batch_size, args.max_length))


if __name__ == '__main__':
    main()
