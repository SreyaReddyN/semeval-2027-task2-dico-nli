"""Builds DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb (run: python3 build_track1_reversal_notebook.py)."""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s, tags=None: cells.append(nbf.v4.new_code_cell(s.strip(), metadata={'tags': tags} if tags else {}))

md(r"""
# SemEval-2027 Task 2 (DiCo-NLI), Track 1 English: reversal-aware DeBERTa-v3 NLI

**Runtime:** GPU (Colab: Runtime → Change runtime type → GPU). Runs unchanged on Colab or a plain Linux GPU VM.

**What it does**
- Fine-tunes an NLI-pretrained DeBERTa-v3 (new 4-label head) on the official Track 1 training file.
- Every training pair goes through the model in both directions, (A,B) and (B,A). Loss = classification + 1.0 × symmetric-KL consistency.
- Stage 1: up to 10 epochs, patience 3. Optional stage 2: lr 5e-6, up to 6 epochs, patience 3, kept only if it beats stage 1 on dev.
- Model selection: mean of the three official dev scores (Weighted F1, SoftCons, HardCons) under **joint decoding**.
- Joint decoding: label = argmax_l log p(l | A,B) + log p(rev(l) | B,A). Plain single-direction decoding is reported too.
- 5 seeds; the **final model is the single best seed** (highest mean of the three official joint dev scores), saved as `final_model/`. A seed ensemble is available for comparison only (`ENSEMBLE=True`).
- Official scorer: `evaluation_functions.scorer.score_files` from the task repository.

**Leakage rules:** the model sees only `text1` and `text2`. Instance IDs, `pair_id` and `__flipped` twin links are never used for training, decoding, or pairing. The reversed input is built by swapping the two texts of the same row.

Change settings in the **Parameters** cell only. `SMOKE=True` runs a tiny end-to-end test.
""")

md("## Parameters")
code(r"""
BACKBONE = 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli'
RUN_NAME = 'deberta_v3_base_nli_reversal'
LR = 2e-5
STAGE2 = True
SEEDS = [42, 43, 44, 45, 46]
PAIRS_PER_STEP = 16          # 16 pairs -> 32 model inputs per step (both directions)
MAX_LENGTH = 64
LAMBDA_CONS = 1.0
MAX_EPOCHS = 10
PATIENCE = 3
STAGE2_LR = 5e-6
STAGE2_EPOCHS = 6
STAGE2_WARMUP_FRAC = 0.10
WEIGHT_DECAY = 0.01
ENSEMBLE = False              # True = also score a seed ensemble, for comparison only (never the final model)
TUNE_NEG_BIAS = False         # ensemble only; tuned on dev and reported as such
SAVE_MODELS = True
SMOKE = False                 # True = tiny end-to-end test (64 training rows, 2 seeds, 2+1 epochs)
DATA_DIR = ''                 # folder with the official CSVs you uploaded; '' = use the task repository's final_data
OUT_ROOT = ''                 # '' = Google Drive on Colab, ~/dico_runs/dico_track1_reversal elsewhere
COMPARE_WITH = ''             # optional: another run's folder name, for a side-by-side table at the end
""", tags=['parameters'])

md("## Setup: environment, task repository (data + official scorer), output folder")
code(r"""
import os, sys, subprocess, json, time, math, random, shutil, copy
from pathlib import Path
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers>=4.44,<5', 'sentencepiece', 'accelerate'], check=True)
    from google.colab import drive
    drive.mount('/content/drive')

import numpy as np, pandas as pd, torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

assert torch.cuda.is_available(), 'No GPU. In Colab choose Runtime -> Change runtime type -> GPU.'
GPU = torch.cuda.get_device_name(0)
BF16 = torch.cuda.is_bf16_supported()
print('GPU:', GPU, '| bf16:', BF16, '| torch', torch.__version__, '| transformers', transformers.__version__)

HOME = Path('/content') if IN_COLAB else Path.home()
REPO = HOME / 'SemEval-2027-Task-2-DiCo-NLI'
if not (REPO / 'evaluation_functions').is_dir():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git', str(REPO)], check=True)
sys.path.insert(0, str(REPO))
from evaluation_functions.scorer import score_files

def find(name):
    for base in ([Path(DATA_DIR)] if DATA_DIR else []) + [REPO / 'final_data/train', REPO / 'final_data/dev']:
        if (base / name).is_file():
            return base / name
    raise FileNotFoundError(name)
TRAIN = find('dico_nli_train_track1_participant_labeled.csv')
DEV = find('dico_nli_dev_track1_participant_labeled.csv')
DEV_REF = find('dico_nli_dev_track1_reference.csv')
print('Train:', TRAIN, '\nDev:', DEV, '\nDev reference (scorer only):', DEV_REF)

if OUT_ROOT:
    OUT = Path(OUT_ROOT) / RUN_NAME
elif IN_COLAB:
    OUT = Path('/content/drive/MyDrive/DiCoNLI_track1') / RUN_NAME
else:
    OUT = Path.home() / 'dico_runs/dico_track1_reversal' / RUN_NAME
if SMOKE:
    OUT = OUT.with_name(OUT.name + '_SMOKE')
    SEEDS, MAX_EPOCHS, STAGE2_EPOCHS = SEEDS[:2], 2, 1
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / 'train.log'
def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, 'a') as f: f.write(time.strftime('%H:%M:%S ') + s + '\n')
log('Output folder:', OUT)
""")

md("## Data (text only)")
code(r"""
LABELS = ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']
L2I = {l: i for i, l in enumerate(LABELS)}
REV_LABEL = {'EQUIVALENCE': 'EQUIVALENCE', 'FORWARD_ENTAILMENT': 'BACKWARD_ENTAILMENT',
             'BACKWARD_ENTAILMENT': 'FORWARD_ENTAILMENT', 'NEGATIVE_OTHER': 'NEGATIVE_OTHER'}
REV = [L2I[REV_LABEL[l]] for l in LABELS]          # column remap B->A space into A->B space: [0, 2, 1, 3]
assert REV == [0, 2, 1, 3] and [REV[i] for i in REV] == [0, 1, 2, 3]
NEG = L2I['NEGATIVE_OTHER']

train_df = pd.read_csv(TRAIN)
dev_df = pd.read_csv(DEV)
assert len(dev_df) == 660, len(dev_df)
assert set(train_df.label) <= set(LABELS) and set(dev_df.label) <= set(LABELS)
assert not set(train_df.instance_id) & set(dev_df.instance_id)
# Only these columns are used as model input / target. IDs are kept solely to write the submission file.
train_a = train_df.text1.astype(str).tolist(); train_b = train_df.text2.astype(str).tolist()
train_y = train_df.label.map(L2I).to_numpy()
dev_a = dev_df.text1.astype(str).tolist(); dev_b = dev_df.text2.astype(str).tolist()
dev_ids = dev_df.instance_id.astype(str).tolist()
if SMOKE:
    idx = np.random.default_rng(0).choice(len(train_a), 64, replace=False)
    train_a = [train_a[i] for i in idx]; train_b = [train_b[i] for i in idx]; train_y = train_y[idx]
print('Training pairs:', len(train_a), '| dev rows:', len(dev_a))
print(pd.Series(train_y).map(dict(enumerate(LABELS))).value_counts().to_string())
""")

md("## Model, loss, decoding, official scoring")
code(r"""
def load_tokenizer(name):
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:
        print('Fast tokenizer failed (', e, '); using the slow tokenizer of the same checkpoint.')
        return AutoTokenizer.from_pretrained(name, use_fast=False)
tokenizer = load_tokenizer(BACKBONE)

def new_model():
    return AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, num_labels=4, ignore_mismatched_sizes=True,
        id2label=dict(enumerate(LABELS)), label2id=L2I).cuda()

AMP_DTYPE = torch.bfloat16 if BF16 else torch.float16
def encode(a, b):
    enc = tokenizer(a, b, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors='pt')
    return {k: v.cuda(non_blocking=True) for k, v in enc.items()}

def both_directions_logits(model, a, b):
    # One forward pass over 2n inputs: first n are (A,B), last n are (B,A).
    with torch.autocast('cuda', dtype=AMP_DTYPE):
        logits = model(**encode(a + b, b + a)).logits.float()
    n = len(a)
    return logits[:n], logits[n:]

def reversal_loss(logits_ab, logits_ba, y):
    y_rev = torch.tensor([REV[i] for i in y.tolist()], device=y.device)
    cls = 0.5 * (F.cross_entropy(logits_ab, y) + F.cross_entropy(logits_ba, y_rev))
    lp_ab = F.log_softmax(logits_ab, -1)
    lp_ba = F.log_softmax(logits_ba, -1)[:, REV]        # B->A distribution expressed in A->B label space
    kl_ba_ab = F.kl_div(lp_ab, lp_ba, log_target=True, reduction='batchmean')   # KL(P_ba || P_ab)
    kl_ab_ba = F.kl_div(lp_ba, lp_ab, log_target=True, reduction='batchmean')   # KL(P_ab || P_ba)
    cons = 0.5 * (kl_ba_ab + kl_ab_ba)
    return cls + LAMBDA_CONS * cons, cls, cons

@torch.inference_mode()
def dev_logprobs(model, bs=64):
    model.eval(); ab, ba = [], []
    for s in range(0, len(dev_a), bs):
        la, lb = both_directions_logits(model, dev_a[s:s+bs], dev_b[s:s+bs])
        ab.append(F.log_softmax(la, -1).cpu().numpy()); ba.append(F.log_softmax(lb, -1).cpu().numpy())
    return np.concatenate(ab).astype(np.float64), np.concatenate(ba).astype(np.float64)   # ba in its own (B,A) label space

def joint_scores(lp_ab, lp_ba):
    return lp_ab + lp_ba[:, REV]          # score(l) = log p(l|A,B) + log p(rev(l)|B,A)

def official(pred_idx, out_dir=None):
    path = OUT / '_tmp_pred.csv' if out_dir is None else Path(out_dir) / 'dev_predictions.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'instance_id': dev_ids, 'label': [LABELS[i] for i in pred_idx]}).to_csv(path, index=False)
    rep = score_files(DEV_REF, path, output_dir=out_dir, write_outputs=out_dir is not None)
    s = dict(weighted_f1=rep.weighted_f1, soft_cons=rep.soft_cons, hard_cons=rep.hard_cons)
    s['mean3'] = (s['weighted_f1'] + s['soft_cons'] + s['hard_cons']) / 3
    return s

def evaluate(model):
    lp_ab, lp_ba = dev_logprobs(model)
    return official(joint_scores(lp_ab, lp_ba).argmax(1)), official(lp_ab.argmax(1)), lp_ab, lp_ba
""")

md("## Training loop (stage 1 and stage 2)")
code(r"""
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def optimizer_for(model, lr):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if (n.endswith('bias') or 'LayerNorm' in n or 'layernorm' in n.lower()) else decay).append(p)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': WEIGHT_DECAY},
                              {'params': no_decay, 'weight_decay': 0.0}], lr=lr)

def run_stage(model, seed, stage, lr, max_epochs, warmup_steps_fn, prev_best=-1.0):
    steps_per_epoch = math.ceil(len(train_a) / PAIRS_PER_STEP)
    opt = optimizer_for(model, lr)
    sched = get_linear_schedule_with_warmup(opt, warmup_steps_fn(steps_per_epoch), steps_per_epoch * max_epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=not BF16)
    rng = np.random.default_rng(seed * 100 + stage)
    best, best_state, best_epoch, bad, hist = -1.0, None, 0, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train(); t0 = time.time(); tot = tc = tk = 0.0
        order = rng.permutation(len(train_a))
        for s in range(0, len(order), PAIRS_PER_STEP):
            ix = order[s:s+PAIRS_PER_STEP]
            la, lb = both_directions_logits(model, [train_a[i] for i in ix], [train_b[i] for i in ix])
            loss, cls, cons = reversal_loss(la, lb, torch.as_tensor(train_y[ix], device='cuda'))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); tc += cls.item(); tk += cons.item()
        n = steps_per_epoch
        joint, single, _, _ = evaluate(model)
        row = dict(stage=stage, epoch=epoch, loss=tot/n, cls=tc/n, cons=tk/n, minutes=(time.time()-t0)/60,
                   **{f'joint_{k}': v for k, v in joint.items()}, **{f'single_{k}': v for k, v in single.items()})
        hist.append(row)
        improved = joint['mean3'] > best
        if improved:
            best, best_epoch, bad = joint['mean3'], epoch, 0
            best_state = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
        log(f"seed {seed} stage {stage} epoch {epoch}: loss {tot/n:.4f} (cls {tc/n:.4f}, cons {tk/n:.4f}) | "
            f"joint F1 {joint['weighted_f1']:.4f} Soft {joint['soft_cons']:.4f} Hard {joint['hard_cons']:.4f} mean3 {joint['mean3']:.4f} | "
            f"single F1 {single['weighted_f1']:.4f} | {row['minutes']:.1f} min {'[best]' if improved else f'[no gain {bad}/{PATIENCE}]'}")
        if bad >= PATIENCE:
            break
    return best, best_epoch, best_state, hist

def train_seed(seed):
    sd = OUT / f'seed{seed}'
    if (sd / 'result.json').is_file():
        log(f'seed {seed}: already finished, loading saved result'); return json.loads((sd / 'result.json').read_text())
    sd.mkdir(parents=True, exist_ok=True)
    set_seed(seed); model = new_model()
    b1, e1, st1, h1 = run_stage(model, seed, 1, LR, MAX_EPOCHS, lambda spe: spe)          # 1 epoch warmup, linear decay to 0 at MAX_EPOCHS
    model.load_state_dict(st1); hist = h1; used_stage2 = False; b2 = e2 = None
    if STAGE2:
        set_seed(seed + 1000)
        b2, e2, st2, h2 = run_stage(model, seed, 2, STAGE2_LR, STAGE2_EPOCHS, lambda spe: int(round(STAGE2_WARMUP_FRAC * spe * STAGE2_EPOCHS)))
        hist += h2
        if b2 > b1:
            model.load_state_dict(st2); used_stage2 = True
        else:
            model.load_state_dict(st1)
        log(f'seed {seed}: stage 2 best mean3 {b2:.4f} vs stage 1 {b1:.4f} -> keep {"stage 2" if used_stage2 else "stage 1"}')
    pd.DataFrame(hist).to_csv(sd / 'history.csv', index=False)
    lp_ab, lp_ba = dev_logprobs(model)
    joint = official(joint_scores(lp_ab, lp_ba).argmax(1), sd / 'scores_joint')
    single = official(lp_ab.argmax(1), sd / 'scores_single')
    np.savez_compressed(sd / 'dev_logprobs.npz', instance_id=np.array(dev_ids), logp_ab=lp_ab, logp_ba=lp_ba, labels=np.array(LABELS))
    if SAVE_MODELS:
        model.save_pretrained(sd / 'model', safe_serialization=True); tokenizer.save_pretrained(sd / 'model')
    res = dict(seed=seed, stage1_best_epoch=e1, stage1_mean3=b1, stage2_best_epoch=e2, stage2_mean3=b2, used_stage2=used_stage2,
               **{f'joint_{k}': v for k, v in joint.items()}, **{f'single_{k}': v for k, v in single.items()})
    (sd / 'result.json').write_text(json.dumps(res, indent=2))
    del model; torch.cuda.empty_cache()
    return res

CONFIG = dict(backbone=BACKBONE, lr=LR, stage2=STAGE2, seeds=SEEDS, pairs_per_step=PAIRS_PER_STEP, inputs_per_step=2*PAIRS_PER_STEP,
              max_length=MAX_LENGTH, lambda_cons=LAMBDA_CONS, max_epochs=MAX_EPOCHS, patience=PATIENCE, stage2_lr=STAGE2_LR,
              stage2_epochs=STAGE2_EPOCHS, stage2_warmup_frac=STAGE2_WARMUP_FRAC, weight_decay=WEIGHT_DECAY, smoke=SMOKE,
              amp='bf16' if BF16 else 'fp16', gpu=GPU, torch=torch.__version__, transformers=transformers.__version__,
              selection='mean of official dev weighted_f1, soft_cons, hard_cons under joint decoding', train_rows=len(train_a))
(OUT / 'config.json').write_text(json.dumps(CONFIG, indent=2))
""")

md("## Train all seeds")
code(r"""
t_start = time.time()
results = [train_seed(s) for s in SEEDS]
log(f'All seeds done in {(time.time()-t_start)/60:.1f} min')
res_df = pd.DataFrame(results)
res_df.to_csv(OUT / 'per_seed_results.csv', index=False)
""")

md("## Per-seed results and mean ± spread")
code(r"""
M = ['weighted_f1', 'soft_cons', 'hard_cons', 'mean3']
show = res_df[['seed', 'stage1_best_epoch', 'used_stage2', 'stage2_best_epoch'] + [f'joint_{m}' for m in M] + [f'single_{m}' for m in M]]
print(show.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
summary = {}
for dec in ('joint', 'single'):
    for m in M:
        v = res_df[f'{dec}_{m}']
        summary[f'{dec}_{m}'] = dict(mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0, min=v.min(), max=v.max())
print('\nMean ± std (min–max) over seeds:')
for k, s in summary.items():
    print(f"  {k:20s} {s['mean']:.4f} ± {s['std']:.4f}  ({s['min']:.4f}–{s['max']:.4f})")
""")

md(r"""
## Final model: the best seed

The final model is the single seed with the highest mean of the three official joint dev scores (the same rule used to pick epochs; ties go to the higher joint Weighted F1).
It is copied to `final_model/` with its dev predictions and official scores. No ensemble is used for the final model.
""")
code(r"""
ranked = res_df.sort_values(['joint_mean3', 'joint_weighted_f1'], ascending=False)
best_seed = int(ranked.iloc[0]['seed'])
best_row = ranked.iloc[0].to_dict()
log(f'Best seed: {best_seed} (joint mean3 {best_row["joint_mean3"]:.4f}; '
    f'W-F1 {best_row["joint_weighted_f1"]:.4f}, SoftCons {best_row["joint_soft_cons"]:.4f}, HardCons {best_row["joint_hard_cons"]:.4f})')
src = OUT / f'seed{best_seed}'
FINAL = OUT / 'final_model'
if SAVE_MODELS:
    if FINAL.exists(): shutil.rmtree(FINAL)
    shutil.copytree(src / 'model', FINAL)
z = np.load(src / 'dev_logprobs.npz'); assert list(z['instance_id']) == dev_ids
final_joint = official(joint_scores(z['logp_ab'], z['logp_ba']).argmax(1), OUT / 'final_scores_joint')
final_single = official(z['logp_ab'].argmax(1), OUT / 'final_scores_single')
assert abs(final_joint['mean3'] - best_row['joint_mean3']) < 1e-9, 'final model scores do not match its seed run'
shutil.copy(OUT / 'final_scores_joint' / 'dev_predictions.csv', OUT / 'final_dev_predictions.csv')
final = dict(best_seed=best_seed, selection='highest mean of official joint dev W-F1, SoftCons, HardCons over seeds',
             model_dir=str(FINAL) if SAVE_MODELS else str(src / 'model'), decoding='joint',
             joint=final_joint, single=final_single, used_stage2=bool(best_row['used_stage2']))
(OUT / 'final_model.json').write_text(json.dumps(final, indent=2, default=float))
print(pd.DataFrame([dict(system=f'final model = seed {best_seed}, joint', **final_joint),
                    dict(system=f'final model = seed {best_seed}, single', **final_single)]).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print('\nNOTE: the seed was chosen on dev, so these dev scores are optimistic; the seed mean above is a fairer estimate.')
""")

md("## Optional: seed ensemble (comparison only, off by default)")
code(r"""
ens = {}
if ENSEMBLE:
    Z = [np.load(OUT / f'seed{s}' / 'dev_logprobs.npz') for s in SEEDS]
    for zz in Z: assert list(zz['instance_id']) == dev_ids
    E_ab = np.mean([zz['logp_ab'] for zz in Z], 0); E_ba = np.mean([zz['logp_ba'] for zz in Z], 0)
    np.savez_compressed(OUT / 'ensemble_dev_logprobs.npz', instance_id=np.array(dev_ids), logp_ab=E_ab, logp_ba=E_ba, labels=np.array(LABELS))
    ens = {'ensemble_joint': official(joint_scores(E_ab, E_ba).argmax(1), OUT / 'ensemble' / 'scores_joint'),
           'ensemble_single': official(E_ab.argmax(1), OUT / 'ensemble' / 'scores_single')}
    if TUNE_NEG_BIAS:
        J = joint_scores(E_ab, E_ba); grid = np.round(np.arange(-3, 3.0001, 0.05), 2); best = None
        for b in grid:
            Jb = J.copy(); Jb[:, NEG] += b
            s = official(Jb.argmax(1))
            if best is None or s['mean3'] > best[1]['mean3'] + 1e-12 or (abs(s['mean3'] - best[1]['mean3']) < 1e-12 and abs(b) < abs(best[0])):
                best = (float(b), s)
        Jb = J.copy(); Jb[:, NEG] += best[0]
        ens[f'ensemble_joint_NEGbias{best[0]:+.2f}_TUNED_ON_DEV'] = official(Jb.argmax(1), OUT / 'ensemble' / 'scores_joint_negbias_tuned_on_dev')
        summary['neg_bias_tuned_on_dev'] = best[0]
        print(f"NOTE: the NEGATIVE_OTHER bias ({best[0]:+.2f}) was tuned on dev; that row is optimistic.")
    ens_df = pd.DataFrame([dict(system=k, **v) for k, v in ens.items()])
    ens_df.to_csv(OUT / 'ensemble_results.csv', index=False)
    print('Seed ensemble (comparison only, not the final model):')
    print(ens_df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
else:
    print('Ensemble skipped (ENSEMBLE=False). The final model is the best single seed.')
(OUT / 'summary.json').write_text(json.dumps(dict(config=CONFIG, per_seed=results, summary=summary, final_model=final, ensemble=ens), indent=2, default=float))
(OUT / '_tmp_pred.csv').unlink(missing_ok=True)
""")

md("## Optional: compare with another run")
code(r"""
if COMPARE_WITH:
    other = OUT.parent / COMPARE_WITH / 'summary.json'
    if other.is_file():
        o = json.loads(other.read_text()); rows = []
        for name, S in [(COMPARE_WITH, o), (OUT.name, json.loads((OUT / 'summary.json').read_text()))]:
            if 'final_model' in S:
                f = S['final_model']
                rows.append(dict(run=name, system=f"final model = seed {f['best_seed']} (joint)", **{m: f"{f['joint'][m]:.4f}" for m in ['weighted_f1', 'soft_cons', 'hard_cons']}))
            for dec in ('joint', 'single'):
                rows.append(dict(run=name, system=f'seed mean ({dec})', **{m: f"{S['summary'][f'{dec}_{m}']['mean']:.4f} ± {S['summary'][f'{dec}_{m}']['std']:.4f}" for m in ['weighted_f1', 'soft_cons', 'hard_cons']}))
        cmp = pd.DataFrame(rows); cmp.to_csv(OUT / f'comparison_with_{COMPARE_WITH}.csv', index=False)
        print(cmp.to_string(index=False))
    else:
        print('No summary found for', other)
print('Results saved in:', OUT)
print('Final model:', final['model_dir'])
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                                  'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []}})
out = Path(__file__).with_name('DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb')
nbf.write(nb, out); print('wrote', out)
