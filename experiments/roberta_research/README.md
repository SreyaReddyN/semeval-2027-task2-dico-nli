# RoBERTa Track 1 grouped ablations

See [the audit](AUDIT.md) and [official scorer results](experiment_comparison.csv). Runtime artifacts live under the ignored `runs/` directory. The three matched training arms isolate the effects of reversal KL and increased negative-class weighting. They use the same starting weights, shuffling seed, pair batching, optimizer, learning rate, and epoch-selection rule.

## Reproduce with CUDA or Colab

Use Python 3.10 or newer and an authorized CUDA runtime. In Colab, select a GPU runtime and mount Drive if you want persistent outputs. Set `RUN` to a new persistent directory and `ORG` to a new organizer checkout location. Check free storage before starting. Each epoch that sets a new best saves a standalone RoBERTa checkpoint of about 0.5 GB. For a 10-epoch, three-arm study, allow up to 15 GB for those checkpoints, plus the model cache and dependencies.

```sh
python -m pip install -r experiments/roberta_kl/requirements.txt
nvidia-smi
df -h .

E=experiments/roberta_research
ORG=/tmp/dico-organizer
RUN="$PWD/$E/runs/seed-42"
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git "$ORG"
git -C "$ORG" checkout 2c3e909bfa263a583976d30e2f3fcfc43fedff20

TRAIN="$ORG/final_data/train/dico_nli_train_track1_reference.csv"
DEV="$ORG/final_data/dev/dico_nli_dev_track1_reference.csv"
python "$E/prepare.py" "$TRAIN" "$DEV" "$RUN/split" --exclude-overlaps

for arm in ce kl kl-negative; do
    case "$arm" in
        ce) KL=0; NEG=1 ;;
        kl) KL=0.1; NEG=1 ;;
        kl-negative) KL=0.1; NEG=1.5 ;;
    esac

    python "$E/train.py" "$RUN/split/fit.csv" "$RUN/split/validation.csv" "$ORG" "$RUN/$arm" \
        --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b --device cuda \
        --seed 42 --kl-weight "$KL" --negative-weight "$NEG" >"$RUN/$arm.log" 2>&1 || break
done
python "$E/compare.py" "$RUN/experiment_comparison.csv" \
    --run grouped_validation completed "$RUN/ce" \
    --run grouped_validation completed "$RUN/kl" \
    --run grouped_validation completed "$RUN/kl-negative"
```

The split uses dev text only to screen for overlap. Checkpoint selection uses independent Weighted F1 on the grouped holdout. For each arm, the recorded best epoch also includes the joint decoder's scores. Compare the two decoders using the same holdout. Replicate the matched study with another training seed before expanding the hyperparameter search. Keep the split fixed for seed replication. Choose the arm and decoder on the held-out training subset and then score the locked model on official dev.

```sh
# Replace these two values with the selected arm and its recorded best epoch.
ARM=kl
EPOCH=01
python "$E/inference.py" "$RUN/$ARM/epoch-$EPOCH/checkpoint" "$DEV" "$RUN/locked-dev" --device cuda
sh "$E/score.sh" "$ORG" "$DEV" "$RUN/locked-dev" "$(command -v python)"
```

The inference command reads IDs, pair IDs and input texts, and verifies the checkpoint class mapping. Independent predictions take the model argmax. Joint predictions combine aligned log probabilities for observed text reversals. Each run exports `instance_id,prob_equivalence,prob_forward,prob_backward,prob_negative` and two official-format CSVs. The scorer emits per-class metrics, confusion matrices, and pair errors. Checkpoint directories and run directories are unique. Interrupted runs currently restart in a new run directory.

## Team ensemble

Export each model with the canonical schema and independently verify its checkpoint label mapping before sharing probabilities. The ensemble tool aligns rows by ID.

```sh
python "$E/ensemble.py" "$DEV" "$RUN/team-equal" \
    roberta_probabilities.csv deberta_probabilities.csv modernbert_probabilities.csv
sh "$E/score.sh" "$ORG" "$DEV" "$RUN/team-equal" "$(command -v python)"
```

Pass `--weights` for fixed weighted means or `--vote` for majority vote. Ties use canonical class order. Vote fractions are recorded as such in the run manifest. Weight fitting and stacking require grouped out-of-fold or separately held-out base predictions for all models, with the base label mapping and fold assignments preserved alongside each export. The available historical checkpoints support a two-artifact demo only.

## Local verification

Run the historical suites separately because they use different modules named `metrics`. Set `DICO_ORGANIZER` and `DICO_SCORER_PYTHON` for the scorer integration test if the training interpreter is earlier than Python 3.10.

```sh
python -m pytest -q experiments/roberta-base/tests
python -m pytest -q experiments/roberta_kl/tests
DICO_ORGANIZER="$ORG" DICO_SCORER_PYTHON="$(command -v python)" \
    python -m pytest -q "$E/tests"
```

## Results from the local run

| Official development artifact | Weighted F1 | Macro F1 | SoftCons | HardCons |
| --- | ---: | ---: | ---: | ---: |
| Archived standard predictions | 0.7659 | 0.7417 | 0.8375 | 0.7617 |
| Standard checkpoint, fresh independent inference | 0.5705 | 0.5154 | 0.8231 | 0.6895 |
| Standard checkpoint, fresh joint inference | 0.5690 | 0.5146 | 0.9819 | 0.7473 |
| Equal-weight checkpoint demo, joint inference | 0.6157 | 0.5715 | 0.9314 | 0.7473 |
| Clean-train lexical model, joint inference | 0.5948 | 0.5534 | 0.9350 | 0.6931 |

The two-artifact demo uses the available standard checkpoint and a separate historical reversal smoke checkpoint. It illustrates complementarity and does not establish how the intended historical best checkpoints would ensemble. The best archived predictions lack a matching checkpoint. No verified run reached 0.88.

For the best freshly generated development predictions, the checkpoint demo's per-class F1 is 0.467 equivalence, 0.790 forward, 0.785 backward, and 0.244 negative. Negative recall is 0.189. Of 106 negative examples, 73 were called entailment and 13 equivalence. The clean-train lexical model also struggled with negatives, with 0.179 recall, and misclassified 40 negatives as equivalence. These patterns motivate the matched negative-weight ablation.

Token overlap, directional coverage, relative word count and identity increased holdout Weighted F1 from 0.4897 to 0.6320 under independent inference. Joint inference reached 0.6385 on that holdout and 0.5948 on official development after refitting on the clean full training set. Reproduce the locked CPU diagnostic with:

```sh
python "$E/lexical.py" "$RUN/split/clean_train.csv" "$DEV" "$RUN/lexical-dev" --pair-features
sh "$E/score.sh" "$ORG" "$DEV" "$RUN/lexical-dev" "$(command -v python)"
```

The three matched five-batch tiny-model smoke tests and the 64-batch pretrained RoBERTa previews are execution checks. The tiny KL checkpoint reproduced all holdout probabilities within absolute tolerance `1e-7` after reloading. This machine reported neither CUDA nor MPS. Full matched training, repeated-seed comparison and tuning require additional compute. The initial data split attempt correctly stopped on cross-split duplicates. The first exclusion attempt exposed a one-member stratification category. The final split keeps rare label signatures in the fit set and keeps duplicate normalized text together across source groups.

`stack.py` supports a dedicated meta-training holdout. Provide probability exports in identical model order on the two splits. Use `--features hard --estimator tree` for integer vote vectors, `--features one-hot --estimator logistic` for one-hot votes, or `--features probability` with either estimator. The command rejects overlap by instance ID, pair ID, and normalized pair text. The operator must verify that every base model's fitting and selection excluded the meta holdout. The probability files alone cannot establish that provenance.

```sh
python "$E/stack.py" "$RUN/meta_holdout.csv" "$DEV" "$RUN/team-stack" \
    --base-models roberta deberta modernbert \
    --meta-probabilities roberta_meta.csv deberta_meta.csv modernbert_meta.csv \
    --eval-probabilities roberta_dev.csv deberta_dev.csv modernbert_dev.csv \
    --features one-hot --estimator logistic --held-out-from-all-base-fits
sh "$E/score.sh" "$ORG" "$DEV" "$RUN/team-stack" "$(command -v python)"
```

## Extended search

`tune.py` runs a bounded TPE search with median pruning and an SQLite trial ledger. It compares CE, symmetric reversal KL, Jensen–Shannon reversal consistency, and joint supervision on reversal-aligned logits, with optional CE-only warm-up. The search varies learning rate, weight decay, warm-up fraction, scheduler, dropout, maximum length, microbatch size, effective batch size and negative-class weight. Its objective uses only grouped internal validation and defaults to official Weighted F1 after joint decoding. Use `--selection-decoder independent` for a matched independent-decoding study. On an Apple machine with a usable Metal backend, pass `--device mps` to the same trainer or tuner. Trials retain metrics and probabilities, and `refit.py` saves checkpoints from the chosen configuration under a new run directory.

```sh
python -m pip install -r "$E/study-requirements.txt"
python "$E/tune.py" "$RUN/split/fit.csv" "$RUN/split/validation.csv" "$ORG" "$RUN/nli-study" \
    --model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
    --revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb \
    --device cuda --trials 12 --epochs 6 --seed 42
# Pass the *-best.json from the completed NLI study.
python "$E/refit.py" "$RUN"/nli-study/*-best.json "$RUN/nli-refit-42" --seed 42
python "$E/refit.py" "$RUN"/nli-study/*-best.json "$RUN/nli-refit-43" --seed 43
```

The initial NLI checkpoint has already learned to classify entailment, neutrality and contradiction. Fine-tuning replaces its three-way classifier with a four-way DiCo-NLI classifier. The matched RoBERTa-base initializations establish how much NLI transfer helps under the same split. Prioritize a comparison between initialization and loss choices before adding external augmentation or testing a larger checkpoint. The initial CPU diagnostic uses frozen [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sentence embeddings and optionally both directions of the pinned [NLI checkpoint](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli/tree/6f5cf0a2b59cabb106aca4c287eed12e357e90eb). Its separate NLI base weights are public pretrained resources.

For browser Colab, open [colab_study.ipynb](colab_study.ipynb) and upload the accompanying source ZIP into its first code cell. That bundle contains Git-tracked source and a revision marker. The study directory under `/content` lasts for the runtime session. Copy it to persistent storage if you plan to resume after that session ends. Keep the ZIP and the notebook on the same Git revision.

### CPU transfer results

| Configuration | Split | Weighted F1 | SoftCons | HardCons |
| --- | --- | ---: | ---: | ---: |
| Lexical features, joint | Grouped validation | 0.6385 | 0.9688 | 0.7344 |
| Frozen MiniLM and lexical features, best independent | Grouped validation | 0.6638 | 0.9063 | 0.7109 |
| Frozen MiniLM, lexical, and bidirectional NLI scores, joint | Grouped validation | 0.7766 | 0.9570 | 0.8320 |
| Frozen MiniLM, lexical, and bidirectional NLI scores, locked joint | Official development | 0.7681 | 0.9567 | 0.8375 |

The frozen NLI head substantially improved all four class F1 scores relative to the available historical checkpoint ensemble. Its official development F1 by class is 0.7608 equivalence, 0.8448 forward, 0.8259 backward and 0.5393 negative. Negative recall remains the lowest at 0.4528. A negative-class logit offset reduced grouped cross-fitted Weighted F1 from 0.7766 to 0.7631, so the final model kept its original probabilities. Five-epoch MiniLM cross-encoder fine-tuning reached only 0.4629 with CE and 0.4669 with ramped JS on grouped validation. The three-trial tiny-model study verified the tuner and checkpoint refit path.

The locked frozen result refits on the clean full training set after selecting `C=1` and joint decoding on the grouped holdout. Reproduce using the pinned public checkpoints:

```sh
python "$E/semantic.py" "$RUN/split/clean_train.csv" "$DEV" "$RUN/frozen-nli-dev" \
    --nli-model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli --c 1
sh "$E/score.sh" "$ORG" "$DEV" "$RUN/frozen-nli-dev/c-1" "$(command -v python)"
```

The first DeBERTa Metal fine-tune exhausted unified memory in backpropagation before emitting a scored epoch. The lower-memory comparison uses frozen word embeddings, gradient checkpointing, and four-pair microbatches. The 32-token cap covers all observed clean training examples for this tokenizer (maximum 26).

### Local Metal follow-up

The compact CE run saved a finite first epoch, then hit a nonfinite loss in epoch two. Joint decoding of that saved checkpoint reached 0.7030 Weighted F1 on grouped validation. I continued from it with a reset optimizer, lower learning rate, six frozen lower blocks and joint supervision. Three further scored epochs raised joint validation Weighted F1 to 0.7246, 0.7392, then 0.7531. The last checkpoint's joint HardCons was 0.7930. This sequence changes training stage, loss and trainable layers, so it measures improvement along the continuation and does not isolate the cause.

A 20% blend of that checkpoint with the frozen NLI model scored 0.7704 on the same holdout, below the frozen model's 0.7766. The remaining blend candidates also fell short. I kept the frozen NLI model as the official development result. Reloading its saved pipeline reproduced a sample of development probabilities within `3.1e-7` absolute error. The full Colab GPU study requires Google consent. The local two-trial smoke study verified that the tuner can select by the official joint decoder score.
