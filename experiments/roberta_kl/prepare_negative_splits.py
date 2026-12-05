"""Verify organizer data and separate training, checkpoint selection and calibration."""
import argparse
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from hard_negative_augmentation import pair_keys
from official_outputs import dump_json
from train_roberta_kl import load_data


def verify_data(data, reference):
    fields = ['pair_id', 'text1', 'text2', 'label']
    return data.set_index('instance_id')[fields].sort_index().equals(
        reference.set_index('instance_id')[fields].sort_index())


def split_data(train, dev, seed):
    if (set(train.instance_id) & set(dev.instance_id)
            or set(train.pair_id) & set(dev.pair_id)):
        raise ValueError('Official split IDs overlap')
    heldout_keys = set(pair_keys(dev))
    overlap = [key in heldout_keys for key in pair_keys(train)]
    clean = train.loc[~train.pair_id.isin(train.loc[overlap, 'pair_id'])].reset_index(drop=True)
    groups = [repr(key) for key in pair_keys(clean)]
    fold = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    parts = [test for _, test in fold.split(clean, clean.label, groups=groups)]
    frame_parts = {
        'fit': clean.drop(index=[*parts[0], *parts[1]]),
        'validation': clean.iloc[parts[0]].copy(),
        'calibration': clean.iloc[parts[1]].copy(),
    }
    for name, frame in frame_parts.items():
        if set(frame.label) != set(clean.label):
            raise ValueError(f'{name} does not contain all observed classes')
        if any(set(frame.pair_id) & set(other.pair_id)
               for other_name, other in frame_parts.items() if other_name != name):
            raise ValueError('Source group crossed a split boundary')
    return frame_parts, len(train) - len(clean)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('train', 'dev', 'train_reference', 'dev_reference', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    train, dev, train_ref, dev_ref = [
        load_data(path, name) for path, name in [
            (args.train, 'train'), (args.dev, 'dev'),
            (args.train_reference, 'train reference'), (args.dev_reference, 'dev reference')]]
    if not verify_data(train, train_ref) or not verify_data(dev, dev_ref):
        raise ValueError('Drive data does not match the pinned organizer references')
    parts, excluded = split_data(train_ref, dev_ref, args.seed)
    args.output.mkdir(parents=True)
    for name, frame in parts.items():
        frame.to_csv(args.output / f'{name}.csv', index=False)
    dump_json(args.output / 'split.json', {'seed': args.seed, 'excluded_rows': excluded,
                                         'rows': {name: len(frame) for name, frame in parts.items()}})


if __name__ == '__main__':
    main()
