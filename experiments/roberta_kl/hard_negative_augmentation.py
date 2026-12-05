"""Generate review candidates and materialize only explicitly approved negatives."""
import argparse
import hashlib
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd

from metrics import LABELS
from official_outputs import read_probabilities


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def normalized_pair(a, b):
    return tuple(sorted((normalized(a), normalized(b))))


def pair_keys(data):
    return [normalized_pair(a, b) for a, b in zip(data.text1, data.text2)]


def identifier(source, transform, a, b):
    payload = '\0'.join((source, transform, a, b))
    return 'hardneg-' + hashlib.sha256(payload.encode()).hexdigest()[:24]


PATTERNS = [
    ('negation', r'\b(is|are|was|were|can|will|does|do|did)\b', lambda m: m[0] + ' not'),
    ('quantifier', r'\b(all|some|none|every|exactly|at least|at most)\b',
     lambda m: {'all': 'some', 'every': 'some', 'some': 'none', 'none': 'some',
                'exactly': 'at least', 'at least': 'at most', 'at most': 'at least'}[m[0].lower()]),
    ('entity', r'\b(Paris|London|France|Germany|Monday|Tuesday|John|Mary)\b',
     lambda m: {'paris': 'London', 'london': 'Paris', 'france': 'Germany', 'germany': 'France',
                'monday': 'Tuesday', 'tuesday': 'Monday', 'john': 'Mary', 'mary': 'John'}[m[0].lower()]),
    ('predicate', r'\b(likes|loves|opens|closes|accepts|rejects|wins|loses|buys|sells)\b',
     lambda m: dict(likes='dislikes', loves='hates', opens='closes', closes='opens',
                    accepts='rejects', rejects='accepts', wins='loses', loses='wins',
                    buys='sells', sells='buys')[m[0].lower()]),
]


def vocabulary(train):
    tokens = re.findall(r"\b[^\W\d_]{4,}\b", ' '.join(train.text2).casefold())
    counts = pd.Series(tokens, dtype=str).value_counts()
    return sorted(counts[counts.ge(2)].index)


def edits(row, corpus_words):
    for name, pattern, replacement in PATTERNS:
        yield name, re.sub(pattern, replacement, row.text2, count=1, flags=re.IGNORECASE)
    if len(corpus_words) < 2:
        return
    matches = list(re.finditer(r"\b[^\W\d_]{4,}\b", row.text2))
    for index, match in enumerate(reversed(matches[-2:])):
        offset = int(hashlib.sha256(f'{row.instance_id}:{index}'.encode()).hexdigest(), 16)
        word = corpus_words[offset % len(corpus_words)]
        if word == match[0].casefold():
            word = corpus_words[(offset + 1) % len(corpus_words)]
        yield f'lexical_substitution_{index}', row.text2[:match.start()] + word + row.text2[match.end():]


def candidates(train, seed):
    seen = set(pair_keys(train))
    rows = []
    words = vocabulary(train)
    for row in train.loc[train.label != LABELS[-1]].sample(frac=1, random_state=seed).itertuples():
        for name, changed in edits(row, words):
            key = normalized_pair(row.text1, changed)
            if changed == row.text2 or key in seen or key[0] == key[1]:
                continue
            seen.add(key)
            rows.append({'candidate_id': identifier(row.instance_id, name, row.text1, changed),
                         'source_instance_id': row.instance_id, 'transformation': name,
                         'text1': row.text1, 'text2': changed, 'review_label': '', 'reviewer': ''})
    return pd.DataFrame(rows, columns=['candidate_id', 'source_instance_id', 'transformation',
                                       'text1', 'text2', 'review_label', 'reviewer'])


@lru_cache(maxsize=16384)
def tokens(text):
    return frozenset(re.findall(r'\w+', text))


def near_duplicate(key, other):
    def similarity(a, b):
        first, second = tokens(a), tokens(b)
        return len(first & second) / max(1, len(first | second))
    a, b = key
    c, d = other
    return max(min(similarity(a, c), similarity(b, d)),
               min(similarity(a, d), similarity(b, c))) >= .9


def materialize(train, reviewed, count, seed):
    if count < 1 or reviewed.candidate_id.duplicated().any():
        raise ValueError('Expected positive count and unique candidate IDs')
    if set(reviewed.review_label) - {'', 'REJECT', *LABELS}:
        raise ValueError('Unexpected review decision')
    supplied = reviewed.loc[reviewed.review_label.eq(LABELS[-1])]
    sources = train.set_index('instance_id', drop=False)
    seen = set(pair_keys(train))
    negatives = pair_keys(train.loc[train.label.eq(LABELS[-1])])
    accepted = []
    words = vocabulary(train)
    groups = set(train.pair_id)
    for row in supplied.sample(frac=1, random_state=seed).itertuples():
        if not row.reviewer.strip() or row.source_instance_id not in sources.index:
            raise ValueError('Approved rows require a reviewer and a known training source')
        parent = sources.loc[row.source_instance_id]
        edited = dict(edits(parent, words)).get(row.transformation)
        if (parent.label == LABELS[-1] or row.text1 != parent.text1 or row.text2 != edited
                or edited is None or edited == parent.text2 or row.candidate_id != identifier(
                    row.source_instance_id, row.transformation, row.text1, row.text2)):
            raise ValueError('Candidate does not match its training source and transformation')
        key = normalized_pair(row.text1, row.text2)
        if key in seen or key[0] == key[1] or any(near_duplicate(key, other) for other in negatives):
            continue
        if row.candidate_id in sources.index or row.candidate_id in groups:
            raise ValueError('Synthetic ID collides with existing IDs')
        seen.add(key)
        negatives.append(key)
        record = {key: parent[key] for key in ('text1_lang', 'text2_lang') if key in parent}
        record.update(instance_id=row.candidate_id, pair_id=row.candidate_id,
                      text1=row.text1, text2=row.text2, label=LABELS[-1], labels=3,
                      augmentation_source=row.source_instance_id, transformation=row.transformation,
                      augmentation_reviewer=row.reviewer)
        accepted.append(record)
        if len(accepted) == count:
            break
    if len(accepted) < count:
        raise ValueError(f'Only {len(accepted)} approved unique candidates available for {count}')
    return pd.concat([train, pd.DataFrame(accepted[:count])], ignore_index=True)


def main():
    from train_roberta_kl import load_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['generate', 'materialize', 'mine'])
    parser.add_argument('train', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--oof-probabilities', type=Path)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    train = load_data(args.train, 'training')
    if args.mode == 'generate':
        result = candidates(train, args.seed)
    elif args.mode == 'materialize':
        if not args.review:
            parser.error('materialize requires --review')
        result = materialize(train, pd.read_csv(args.review, dtype=str, keep_default_na=False),
                             args.count, args.seed)
    else:
        if not args.oof_probabilities:
            parser.error('mine requires training-only grouped out-of-fold probabilities')
        _, probabilities = read_probabilities(args.oof_probabilities, train.instance_id)
        probability = probabilities[range(len(train)), train.labels]
        result = train.assign(gold_probability=probability)
        result = result.loc[result.label.eq(LABELS[-1])].sort_values('gold_probability')
    with args.output.open('x') as stream:
        result.to_csv(stream, index=False)


if __name__ == '__main__':
    main()
