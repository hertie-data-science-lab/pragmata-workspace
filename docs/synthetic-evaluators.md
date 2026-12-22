# Synthetic evaluators

One evaluator per task, fine-tuned on the pooled human annotations, then applied to unlabelled populations. `train_evaluators.py` trains, `predict_evaluators.py` stages and applies, `score_synthetic_predictions.py` and `evaluator_report.py` turn the output into [deliverables](report-deliverables.md).

Per-task configuration lives in [`configs/eval/training/`](../configs/eval/training/) as a shared `_common.yaml` deep-merged with one file per task, the same shape as `querygen_specs/_runtime.yaml`. The training and prediction runs themselves need the GPU host, whose dependencies are deliberately outside this workspace's lock - see [below](#the-gpu-training-environment-and-why-the-workspace-venv-cannot-train).

| Target | Does | Where it runs |
|---|---|---|
| `make eval-train-inputs` | pools the frozen export into `data/eval-inputs/training/<task>.csv`; with `FOLD=<k>` (and `REP=<r>`), [one fold](#training-and-predicting-one-fold) of it | either box, CPU-only |
| `make eval-train-seqlen` | reports how much of each task's input the default sequence length truncates | either box, CPU-only |
| `make eval-train TASK=<task>` | trains one evaluator into `data/eval/train_outputs/<run_id>/` | GPU host |
| `make eval-audit-queries` | prints what can straddle a split or a fold, as counts: queries with several records, near-duplicate queries, shared grounding text, reused retrieval chunks | either box, CPU-only - needs the eval pin |
| `make eval-folds` | builds the [cross-fitting folds](#cross-fitting-folds) into `configs/eval/folds/` | either box, CPU-only - needs the eval pin |
| `make eval-predict-inputs POPULATION=<p>` | stages the unlabelled per-task CSVs into `data/eval-inputs/predict/<p>/` | either box, CPU-only |
| `make eval-predict TASK=<t> POPULATION=<p> RUN_ID=<id>` | applies one evaluator into `data/eval/prediction_outputs/<run_id>-<p>/` | GPU host |
| `make eval-crossfit-assemble TASK=<t>` | puts a task's K fold predictions of one repetition together as one cross-fitted prediction directory per population | either box, CPU-only |
| `make eval-score-synthetic POPULATION=<p>` | `synthetic_metric_estimates.<p>.csv`, from the cross-fitted prediction unless `SINGLE_MODEL=1` | CPU box - it scores through the eval pin, so it needs the workspace venv and `PRAGMATA_EVAL_SRC` |
| `make eval-model-metrics` | `evaluator_metrics.csv` | either box, CPU-only |
| `make eval-model-calibration` | `evaluator_calibration.csv` - re-predicts, so it needs a GPU | GPU host |

The fine-tuning itself is done by `tlmtc`, the library pragmata's eval module wraps; it comes up throughout, mostly where its defaults had to be overridden.

**Prediction has no YAML configs.** Training's parameters are committed as data because they are pins behind published numbers; prediction's two choices - which population, which evaluator run - are CLI arguments.

## The GPU training environment, and why the workspace venv cannot train

Two things are pinned separately, for different reasons.

**The pragmata source** is the third of the [three pins](report-deliverables.md#the-three-pins). `PRAGMATA_EVAL_SRC` in `.env` points at a checkout that the script puts first on `sys.path`, shadowing the installed annotation pragmata - which for the pilot is a frozen demo commit with no eval module at all. The script tries a plain `import pragmata.api.eval` first and only falls back to the checkout when that finds no eval module, printing which one answered, so a run log names the commit it trained against.

**The training extra is not in `uv.lock`, and the workspace venv cannot train.** The lock resolves `torch 2.12.0+cu130`; the evaluators are trained on `torch 2.9.1+cu128`, and one lock cannot hold both. The cu128 build was chosen when Hertie's `ds01` host was on driver 535.309.01, which capped it at CUDA 12.2. The host is now on driver 580.178.04 (CUDA 13.0), so that cap is no longer the reason: the pinned training environment is kept for reproducibility - a retrained evaluator comes out of the environment the existing ones did - and it runs on the current driver (verified: `torch 2.9.1+cu128`, CUDA available, a training run through). Training runs in a container, not on the host, where GPU compute is disabled by site policy. Create the container with the workspace mounted, then build the training environment by running the installs from *outside* `/workspace`. Inside it, uv picks up this repo's `pyproject.toml`, whose `constraint-dependencies` pin of `torch==2.12.0` makes the resolution fail. The full transitive pin set is [`configs/eval/train-requirements.txt`](../configs/eval/train-requirements.txt).

Inside the container `.venv/bin/python` is the *host's* venv and cannot train, so point the targets at the training venv per run:

```bash
container-attach pragmata-eval-train
cd /workspace
make eval-train TASK=retrieval PY=$HOME/train-venv/bin/python
```

`PRAGMATA_EVAL_SRC` is neither needed nor present in the container - it is not under `/workspace`, and only the workspace is mounted. It does not have to be: the training venv installs `pragmata[eval]` at the eval pin, which `train-requirements.txt` pins by commit, so there is one pragmata and nothing to shadow. That pin is a `git+https://` URL: the repository is public, so a fresh container installs it with no GitHub key.

The three GPU targets refuse to start on an interpreter that cannot see a GPU, and name the two usual causes: the host's venv used inside the container, and site policy on the host outside a container. `--use-cpu` is the deliberate escape hatch for a smoke test.

## Training

> **NB: where the export tree is read from differs by box, and `eval-train-inputs` handles it.** `transfer-pull` writes only under `data/transfer/`, so on the GPU host the freeze arrives at `data/transfer/exports-frozen/<FREEZE_DATE>/`, while the default is the CPU-side `data/annotation/exports-frozen/<FREEZE_DATE>/`. When the default is absent and the pulled copy is present, the target uses the pulled copy and says so. It is the same freeze either way - the date comes from the committed pin. An explicitly passed `EXPORTS=` is never silently substituted: if that tree is missing, the run fails.

**`eval-train-inputs`** pools the frozen export into one CSV per task, deriving the programme list from the tree rather than carrying one, and filtering to submitted responses.

**`eval-train-seqlen`** trains nothing, and is worth re-running whenever the export moves materially, because truncation is silent. It measures items - each record's responses consolidated by majority, the grain tlmtc trains on - rather than the CSV's per-response rows:

| task | items | median tokens | over the 1024 default | at the configured length |
|---|---|---|---|---|
| retrieval | 1,561 | 690 | 10.6% | left at 1024 |
| generation | 713 | 690 | 15.8% | `3072` - 100% covered |
| **grounding** | **447** | **4,056** | **100.0%** | `6144` - 88.1% covered |

Every grounding item was being cut off at the default - the model never saw a complete input. Raising it further is steep: 8192 would still truncate 3.8%, at more memory than a 40GB A100 has at `batch_size=1`.

**Batch size follows from that sequence length.** tlmtc's default of 32 suits retrieval and generation, but grounding at 6144 tokens wants `BATCH_SIZE=4` - the same memory ceiling that forced `batch_size=1` during its training, biting less hard at inference.

**What the configuration rests on.** The base model is `jhu-clsp/mmBERT-base`, pinned explicitly rather than left to pragmata's default: it beat `answerdotai/ModernBERT-base` on every task tested, and the exports are substantially German, which is why a multilingual base wins. **Which labels are trained** is one table, `TRAINED_LABELS` in `scripts/eval/eval_common.py`, read by staging, training, the fold build and every provenance record. Its rule is the reporting floor: a label is trained only if it can be reported, which takes 20 items in its smaller class. Retrieval trains all three of its labels and generation all five. Grounding trains **two of its five**, `unsupported_claim_present` and `contradicted_claim_present`: `support_present` and `source_cited` have too few negative items for any split to give tlmtc full class support, and `fabricated_source` is under the floor. Two labels are trained although they are under it, both forced from outside: `contradicted_claim_present`, because tlmtc refuses a task with fewer than two labels - it is trained and not reported - and generation's `unsafe_content`, because pragmata's score contract requires all five generation columns in a prediction, so dropping it would leave `eval score` refusing the frame and every generation metric with it. The grounding runs behind the reports published so far were trained on three labels, `fabricated_source` among them; a run's own `label_names` say which it has. That narrowing is what makes grounding trainable, and also what stops its predictions being scorable ([below](#the-synthetic-estimates)).

## Cross-fitting folds

A single split gives a held-out prediction to a quarter of the annotated items. K-fold cross-fitting gives one to all of them: the queries are cut into K folds and each fold is predicted by a model trained on the other K-1. That is done R times over, each repetition a different partition (default 3 × 5), label-blind random and redrawn only where the training library would refuse a fold. **`make eval-folds`** builds that assignment once, on the pinned freeze, into `configs/eval/folds/`; it is committed, and retraining, the LLM judge and the DSL correction all read the same file.

| File | Holds |
|---|---|
| `folds.csv` | `record_uuid, query_key, programme, fold_rep0 … fold_rep<R-1>` - one row per annotated record, one fold column per repetition |
| `folds.csv.provenance.json` | freeze date, `export_sha256` (the export files it was built from, which staging compares), K, R, seed, `rep_seeds` and `deal_seeds`, the `draws` - per repetition the seed kept and every rejected draw with the label, fold and counts that rejected it - `query_key_version`, counts, the held-out folds lacking a class, and `output_sha256` - the hash every consumer names the assignment by |
| `folds.feasibility.md` | the draws, kept and rejected; per label: items by class, whether it is trained and whether it reaches the reporting floor; per repetition: positives and negatives per task × label × held-out fold, and the least any training remainder is left with |

All three are publishable: ids and counts, no annotator ids and no query text. `record_uuid` is the content hash the [curation keep-lists](../reproducibility/2026-07-01-annotation-curation/README.md) already publish.

**The fold belongs to the query, but the file is keyed by record.** The grounding export has no query column - its text is the answer and the context set - so a grounding row reaches its fold only through `record_uuid`, which every staged CSV of every task carries. `query_key` is what the folds were grouped on: sha256 over nothing but the question's letters and digits, in order (`ec.query_key`, key version 2). HTML entities are unescaped; the text goes through Unicode NFKC and `casefold()`; `ä ö ü` become `ae oe ue` and any other accent is dropped; zero-width characters, soft hyphens and byte-order marks are deleted; and whitespace, punctuation, quotes and dashes are removed altogether. So a trailing space, a missing question mark, curly quotes, `Gebühr`/`Gebuehr` or `&amp;` do not make one question two. That is deliberately coarse: a key is a function of the text, so it can only merge questions, never split one, and two questions sharing a fold cost nothing. What it cannot see is a rewording - a typo, a dropped word - and for that it is not the check: the [audit](#what-the-audit-counts) counts near-duplicates by similarity instead.

The assignment records the key version it was built under (`query_key_version`), and every consumer refuses one keyed under another: a corpus record's fold is found by keying its query now and looking the key up in the assignment, which only works if both were keyed the same way. An assignment built before the version existed has to be rebuilt.

**Tracing a grounding record to its query needs the curated corpus.** Where the same record was annotated for retrieval or generation, the export supplies the query text. Where it was not - 222 of the 621 curated grounding records sit in neither other task's keep-list - the text comes from `data/publikationsbot/*_combined.curated.jsonl` through pragmata's own `derive_record_uuid`, under the same two-place rule as [the corpus population](#getting-the-data-in-and-out). On the pinned freeze a record that can be traced through neither is an error.

**How the folds are cut.** Grouped by query, so every row of a question lands in one fold in all three tasks. Stratified by programme as a hard rule: a programme's per-fold query counts never differ by more than one. Otherwise **label-blind random, redrawn only where the training library would refuse a fold**: within a programme the queries are put in a seeded random order and dealt round-robin, the deal carrying on from one programme to the next. The order is that of sha256 over the seed, the programme and the query key - a seeded permutation that needs no random number generator - so a deal is a pure function of the queries, their programmes, K and the seed, and of nothing else: not row order, not a library version, and not one label value. An earlier version balanced the folds on label prevalence; that made the partition a function of the outcome it is used to estimate, in the service of labels too rare to report anyway, and it is gone.

**Repetitions.** `REPS=` such partitions are dealt (default 3), repetition r at `SEED + r` unless that draw is rejected (below), each into its own column of `folds.csv`. A repetition does not depend on the others: repetition 0 is the same partition however many are built beside it. **Repetition 0 is the primary partition** - the one the corrected estimates and the headline tables use. The others exist to show how much a number moves with the partition. A repetition's seed (`rep_seeds` in the sidecar) is also the seed its fold runs are trained at - `SEED + r` whatever seed it ended up dealt at (`deal_seeds`) - so three repetitions of five folds are fifteen runs per task, and the spread across repetitions carries partition and training-seed variance together - they are not separated. `ec.load_folds(path, rep)` hands back one repetition at a time.

**The one way the partition depends on the labels: a draw that cannot be trained is rejected.** The deal never looks at a label, but the training library does, and some deals it will not train on. For every label that is *trained* ([which](#training)), in every fold of a draw, the build checks both sides:

| Side | Required | Why |
|---|---|---|
| training remainder | at least 3 items of each class | tlmtc cuts a stratified validation split out of the remainder and needs the class on both sides of it; it failed with two |
| held-out fold | both classes | the held-out fold is tlmtc's test file, and tlmtc 0.4.2's data contract requires positive and negative examples in every label column of it - the run is refused before it starts |

A draw that fails any case is rejected whole, and the repetition is dealt again, exactly as blindly, at the next seed of a fixed sequence: `SEED + r`, then `+ 1000` each time, up to 50 draws. The repetition is the first draw of that sequence that passes. So the labels can reject a draw and they never place a query: the partition is a uniform random deal, conditional on every fold being trainable. Classes are counted as training will see them - pragmata's own consolidation of each item's responses over the trained labels, tie rule included - which is why a strict-majority count would not do.

**Every rejected draw is on record.** Per repetition, the sidecar's `draws` gives the seed its fold runs train at, the seed it was dealt at, the number of draws rejected, and for each rejected draw its seed and the label, fold, side and counts that rejected it; `n_rejected_draws` is the total and `redraw_labels` names the labels responsible. `folds.feasibility.md` carries the same under "Draws", and the build prints it. **A build with no rejected draw is label-blind outright** - `redraw_labels` is empty and no label had any part in the partition. On the pinned freeze the labels that can reject a draw are the two trained ones under the reporting floor, grounding's `contradicted_claim_present` and generation's `unsafe_content`; which did, and how often, is in the committed sidecar.

If no draw of a repetition passes - a trained label with fewer items of a class than there are folds never can - the build prints the report, names each fold, label and side that the first, plain deal lacks with its counts, **exits non-zero and writes nothing**. What to do about such a label - for one under the reporting floor, not training it - is a decision and not something the build works around.

A label that is *not* trained cannot fail and cannot reject a draw: whatever its values, the folds are the same. A held-out fold that lacks one of its classes only leaves that label's metric undefined in that fold, which is expected under the **reporting floor**: a label is reported only with 20 items in its smaller class. `folds.feasibility.md` marks every such cell, per label, fold and repetition, and the sidecar lists them as `heldout_one_class_folds`.

**What the folds fix.** The single split keeps a *record* together - retrieval groups on `record_uuid`, and a grounding or generation item is one record - but a record is a query-answer pair, so a question the bot answered twice is two records that can land on opposite sides. The folds group by query key, which closes that for every question the key recognises as one.

### What the audit counts

`make eval-audit-queries` prints counts to stdout and writes nothing - no query text, no ids. The first block is per task and programme: the queries holding more than one record, and the items they account for. That bounds what straddles the **single split** and is exact when it is zero; where it is not, the realised number is only on record in each run's `data/*.parquet`, because the split is drawn inside tlmtc. Grounding records that cannot be traced to a query are reported separately, never counted as safe.

"One query" there means one query *key* - the thing the folds are grouped on - so a zero in that block cannot say whether the key is good enough. Four further counts do not go through the key. With a fold assignment (the committed one on the pinned freeze, or `FOLDS=`; repetition 0 unless `REP=` names another) each also says how much lies **across folds**, which is what a cross-fit can leak through:

| Count | What it is | Why it matters |
|---|---|---|
| near-duplicate queries | pairs of distinct keys whose words (`ec.query_words`) have character-trigram Jaccard similarity of at least 0.9, 0.8, 0.7, 0.6, 0.5; pairs in different folds, and the queries involved | a reworded question, a typo or a dropped word is one question to a reader and two to the key. Read 0.8 first; the two lowest rows show how far off the nearest pairs are when the others are empty |
| query text, export against corpus | for records that have both, how many read differently as raw text and how many under the key | an annotated record is keyed by its export text, an unannotated corpus record by its corpus text. A difference under the key is a question that can be dealt into one fold and hashed into another; `eval-folds` warns of it and records the same counts in the sidecar |
| grounding records sharing an answer or a context set | records, groups, and those whose group reaches more than one fold | a grounding item has no query in it: its text *is* the answer and the context set, so two records sharing one share model input whatever their queries are |
| retrieval chunks under more than one query | by chunk text: chunks, the items they are in, and those whose chunk is also in an item of another fold | the chunk is half of a retrieval item's text, and the same chunk is retrieved for many questions. Query-grouped folds do not separate chunks and are not meant to; this is the size of what they leave |

The last two are not failures of the grouping - the folds are grouped by query on purpose - but they are what "held out" does not cover, and belong beside any cross-fitted number for those tasks.

`EXPORTS=` builds from another tree, for development. It then requires `OUT=`: `configs/eval/folds/` only ever holds the assignment built on the pinned freeze. Everything staged from such a tree is stamped as not the freeze, and training or predicting on it needs `NONCANONICAL=1` - see [provenance](#provenance-and-the-freshness-rule). Without a corpus such a build treats each untraceable grounding record as a query of its own, and says so in the sidecar.

### Training and predicting one fold

`FOLD=<k>` switches the four staging and run targets from the single split to one run of the cross-fit. `REP=<r>` names the repetition of the folds it belongs to and defaults to 0, the primary one; a full cross-fit of one task is K runs per repetition, 15 at the default 3 × 5. The assignment is read from `configs/eval/folds/`; `FOLDS=` names another.

| Target | With `FOLD=<k>` (`REP=<r>`, default 0) |
|---|---|
| `make eval-train-inputs FOLD=<k>` | writes `data/eval-inputs/training/rep<r>-fold<k>/<task>.csv` (every row whose query is outside fold k of repetition r) and `<task>.heldout.csv` (that fold itself) |
| `make eval-train TASK=<t> FOLD=<k>` | trains on the first, tests on the second, at the repetition's seed, as run `<t>-rep<r>-fold<k>-s<seed>-c<config hash>` |
| `make eval-predict-inputs POPULATION=fold FOLD=<k>` | writes `data/eval-inputs/predict/rep<r>-fold<k>/<task>.csv`, the held-out items with the labels stripped |
| `make eval-predict TASK=<t> POPULATION=fold FOLD=<k>` | applies that run to it, into `prediction_outputs/<run_id>-fold/` |

**The two training files have different shapes, because they have different readers.** The training CSV is the export's own shape and goes through pragmata like the single-split one: validated, consolidated to one row per item, renamed. The held-out file is handed to tlmtc as `raw_test_csv`, which tlmtc reads itself with no pragmata in between - so it is staged already in tlmtc's shape (`text`, `text_pair`, `split_group`, `label_*`, one row per item), produced by pragmata's own transform under the same grounding label narrowing as the run. The item's id columns sit beside those; tlmtc ignores them.

**The validation split is query-grouped for grounding and generation, record-grouped for retrieval.** tlmtc still cuts a validation set out of the training remainder, and groups it on `split_group` when there is one. For grounding and generation the staged CSV carries the query key in that column, which pragmata passes through untouched. Retrieval cannot: pragmata derives its `split_group` from `record_uuid` and rejects an input column of that name, so its validation split keeps a record's chunks together but not a twice-answered query's two records. That affects early stopping and tuning inside a fold, never the held-out fold itself, which is cut by query for all three.

**What `FOLD=` changes in the configuration.** Two tlmtc arguments are added to `train_kwargs` per run, and are not in `configs/eval/training/`: `raw_test_csv` and `run_id`. Given a test file tlmtc makes no test split, so the pinned `test_size` is not read, and `validation_size: 0.25` becomes a quarter of the training remainder (a fifth of the data at K=5) rather than of the whole pool.

**Staging refuses a fold that cannot be trained**, for all three tasks and before writing anything: tlmtc requires both classes of every trained label in the training frame and in the test file. `make eval-folds` checks the same thing, with a margin on the training side, before it writes an assignment at all - so this refusal is the backstop for an assignment that did not come from it, or for labels that have changed since.

**A fold is never retrained in place.** The run id is deterministic so that prediction can find it, and tlmtc does not refuse a run directory that already exists - it reuses the split parquets inside and trains on those, whatever the staged inputs now say. `eval-train FOLD=` therefore refuses an existing run directory of that id; move or delete it first.

**A fold run's id is its identity: task, repetition, fold, seed and configuration.** `<t>-rep<r>-fold<k>-s<seed>-c<hash>`, where the hash is over the merged training configuration - every value under `configs/eval/training/` as handed to pragmata, plus the labels trained - with the seed and the two per-run keys left out. So the K runs of one cross-fit share a hash, a second seed is a second run beside the first, and a run trained at another configuration can never be picked up as the pinned one's: a run is found by deriving its id from the committed configuration, `REP=` and the seed, not by looking for "the fold 2 run". The repetition is in the id in its own right, although each has its own seed: fold 2 of repetition 0 and fold 2 of repetition 1 hold out different queries whatever either was trained at. A run's `train_provenance.workspace.json` records the repetition, the fold, the seed, the configuration and the labels, so the id can be recomputed from what was trained (`ec.recorded_fold_run_id`).

**Repetitions never mix.** A fold of repetition r is staged under `rep<r>-fold<k>/` and its two sidecars record `rep` and `rep_seed`; `eval-train` reads the repetition from the sidecar, not from the directory name, and refuses a file staged for another one. The same fold number in two repetitions is two different sets of held-out queries, so a held-out file from the wrong repetition would test a model on queries it was trained on.

**A fold run trains at its repetition's seed.** Repetition r of the folds has the seed `rep_seeds[r]` (42, 43, 44 at the defaults), and its K runs are trained at that value - so repetition 0 trains at the pinned seed 42, and the spread across repetitions carries the partition and the training seed together. That holds however the repetition came to be dealt: where a draw was rejected and the folds were dealt at a later seed (`deal_seeds`, [above](#cross-fitting-folds)), the runs still train at `rep_seeds[r]`, and the run id still carries it. `SEED=<s>` overrides it for one run, which is then a different run under its own id and belongs to no cross-fit of the repetition's own seed.

**What a seed varies.** A fold run's seed - its repetition's, or `SEED=<s>` - is written to three places, because tlmtc 0.4.2 passes its own seed to only the first:

| Where | What it seeds |
|---|---|
| `train_kwargs.random_seed` | tlmtc's train/validation split of the training remainder (`random_state = seed + attempt`, up to three attempts) |
| `trainer_args.seed` | Hugging Face `TrainingArguments.seed`. tlmtc builds each model through `model_init`, and the Trainer re-seeds with this value just before calling it, so it fixes the classification head's initialisation, then dropout and every other draw from the global generators |
| `trainer_args.data_seed` | the training sampler, i.e. the order of the batches |

Left alone, the last two stay at the Trainer's default of 42 whatever `random_seed` says, so a "second seed" through `_common.yaml` would re-cut the validation split and then train the same initialisation in the same order. `SEED=` on `eval-train` does **not** vary the fold assignment (that is `REP=`, and `make eval-folds SEED=` when it is built), and a seed does not make a run repeatable bit for bit: `full_determinism` stays off, and for retrieval the Optuna sampler behind `hyperparameter_tuning` is created unseeded inside tlmtc, with no argument that reaches it. Read in tlmtc 0.4.2 and transformers 5.9.0; the training environment pins transformers 5.14.1, where the same three arguments exist but the behaviour has not been re-read. The single-split `eval-train` is untouched and takes neither `SEED=` nor `REP=`.

**Every curated record has a fold, annotated or not.** `folds.csv` lists the annotated records, but the corpus is a superset and a cross-fitted corpus prediction needs a fold for all of it. `ec.corpus_fold_resolver` is the one rule, applied per repetition of the folds: a record the assignment lists has its fold in that repetition; a record it does not list whose *query* it does - another answer to an annotated question - has that query's fold; any other record gets sha256 of the repetition's seed and its query key, modulo K - on the query, so two unannotated answers to one question share a fold, and by the repetition's seed, so that each repetition deals the never-annotated corpus afresh as it deals the annotated queries afresh. So no corpus item is ever predicted by a model trained on its query, labelled and unlabelled items of a fold share one model, and the rule needs no list of the corpus to be reproduced. `make eval-predict-inputs POPULATION=corpus-fold FOLD=<k>` (`REP=<r>`, default 0) stages fold k's share into `data/eval-inputs/predict/rep<r>-corpus-fold<k>/` - the K shares of a repetition partition the corpus population - and `make eval-predict TASK=<t> POPULATION=corpus-fold FOLD=<k>` predicts it with the same fold run into `prediction_outputs/<run_id>-corpus-fold/`. A share is its own population, `corpus-fold`, and never `corpus`: anything that looks for a corpus prediction must not find a fifth of one.

**Cross-fitted numbers are out-of-fold for the weights, not for the configuration.** The values pinned in `configs/eval/training/*.yaml` were chosen on the single-split runs' test metrics - the seed-42 test quarter of the same annotated items. The folds now treat every one of those items as held out for some run. So no fold model predicts an item it was trained on, but every fold model was configured with those items' labels in view, and a cross-fitted metric is optimistic by whatever that selection bought. Say so wherever one is reported. It also fixes what may be compared from here on: a configuration, a seed or a threshold is chosen on a run's **inner validation split**, which tlmtc cuts from the training remainder, and never on the held-out fold. tlmtc writes the validation metric nowhere of its own - `evaluation/` holds test-set metrics only - so `eval-train` copies it into `train_provenance.workspace.json` as `inner_validation` (`metric`, `best`, `best_checkpoint`, `epochs_run`), read from the Trainer state at `logs/checkpoint-*/trainer_state.json`, whose `best_metric` is the value at the checkpoint that was kept and whose `log_history` has every epoch's. With a handful of positives in a validation split that number is noisy; it is the allowed comparison, not a precise one.

**Only the run that held a fold out may predict it.** A fold's items are out-of-sample for exactly one run and training data for every other, the single-split evaluators included, and nothing in the output would show the difference. `eval-predict POPULATION=fold|corpus-fold` defaults `RUN_ID` to the derived id - the run of that repetition, at the repetition's seed and the committed configuration - never to the latest run, and compares the repetition, the fold and the assignment hash in that run's `train_provenance.workspace.json` with the staged file's; a mismatch is refused. The repetition is part of that comparison because fold 1 of repetition 1 was trained on most of what fold 1 of repetition 0 holds out: same assignment file, same hash, same fold number, and in-sample.

**A fold run predicts its own fold and nothing else.** After a cross-fit the newest run for a task is always some fold's, trained on four fifths of the annotated items. So a fold run is never what "the latest evaluator" resolves to, and naming one is refused for `annotated`, `corpus`, `testsplit` and for `eval-model-metrics` and `eval-model-calibration` - each with the command that is right instead. What makes a run a fold run is the `fold` field of its own `train_provenance.workspace.json`, not its name; a run directory with no such record cannot say, and is refused rather than assumed safe. `tests/eval/check_fold_guards.py` holds one refused case per guard.

`tests/eval/check_folds.py` checks all of the above on synthetic data, with plain asserts: `PRAGMATA_EVAL_SRC=<checkout>/src .venv/bin/python tests/eval/check_folds.py`. It runs training and prediction for real up to the tlmtc call, where a stand-in asserts what tlmtc would have been handed. **No fold has been trained on a GPU yet**, so the following are checked against tlmtc 0.4.2's source and input contract but not by a run:

- that `train_tlmtc` accepts the staged `raw_test_csv` and `run_id` end to end, and writes its metrics for the held-out file as it does for its own test split;
- that tlmtc's validation split succeeds inside every fold. It needs both classes of every label on both sides, grouped, in three attempts; with a label down to a handful of positives in the training remainder that is not guaranteed;
- that `evaluator_report.py` reads a fold run as it reads a single-split one - the run's `data/test.parquet` is then the held-out fold as tlmtc narrowed it;
- prediction on the two fold populations, and the move of their output to `<run_id>-fold/` and `<run_id>-corpus-fold/`;
- the corpus rule on the real corpus: it is checked on a synthetic one, and the curated corpus has not been staged by fold.

### Assembling the cross-fitted prediction

The cross-fit leaves K prediction directories per task, population and repetition of the folds, and nothing reads those. `make eval-crossfit-assemble TASK=<t>` puts the K of one repetition together as the two that are read - repetition 0, the primary one, unless `REP=<r>` names another:

| Directory | From |
|---|---|
| `prediction_outputs/<t>-crossfit-rep<r>-s<seed>-c<hash>-annotated/` | the K `<run_id>-fold/` shares of repetition r |
| `prediction_outputs/<t>-crossfit-rep<r>-s<seed>-c<hash>-corpus/` | the K `<run_id>-corpus-fold/` shares of repetition r |

Each has the layout of any other prediction directory - `predictions.csv`, `probabilities.csv`, `pragmata_predict.meta.json`, `predict_provenance.workspace.json` - with the rows in the order of the staged population, so `eval score --prediction-id` takes it as it is. Nothing is predicted and no value is changed: rows are copied as text. It needs no GPU, only the K shares and the staged whole population (`make eval-predict-inputs POPULATION=annotated|corpus`) to check them against - not the runs' checkpoints, and not the staged fold inputs. So the steps need not share a machine: the corpus is staged where the annotation package is installed, the folds are predicted on the GPU host, and the shares are pulled to wherever the assembler runs. What ties them together is content, not location - the hashes each share's record carries, and the item ids in its files. `POPULATION=` assembles one of the two; `REP=` picks the repetition; `SEED=` picks fold runs trained at a seed other than the repetition's own.

**One cross-fit is one repetition.** The K folds of repetition 0 and the K folds of repetition 1 are two partitions of the same items, so a share is never taken across them: the fold runs are derived from the repetition, every share's record has to name it, and each item's fold is worked out in that repetition. Three repetitions give three cross-fitted predictions of each population per task. **Repetition 0's is the primary one** - the one the corrected estimates and the headline tables are computed from; the others say how much a number moves with the partition and the training seed, and are reported as that spread, not averaged into the headline.

What it adds is the checking. Every population asked for is checked before any directory is written, and a directory is written only if all of this holds:

| Check | Against |
|---|---|
| all K shares are present | the ids of the runs of this repetition at the committed configuration and its seed, derived as `eval-train FOLD=` derives them - a share of another repetition, or predicted at another configuration, is not found |
| each directory is the share its name says | the task, population, prediction id and evaluator run id in its own record |
| every share is of the same cross-fit | the repetition, the fold, K, `folds_sha256`, `export_sha256`, seed and configuration hash the predicting run recorded, against the assignment on disk |
| the shares have one shape | columns equal across shares; `predictions.csv` and `probabilities.csv` list the same items in the same order |
| the shares partition the population | every item of the staged population in exactly one share, and nothing else in any |
| every item is in its own fold's share | each record's fold in this repetition worked out from the assignment itself (`folds.csv` for `annotated`, `ec.corpus_fold_resolver` for `corpus`), not from what staging or prediction recorded |
| the annotated population is the assignment's export | `export_sha256` of the staged population against the assignment's |

The sixth is the one the estimates rest on: every unit, labelled or not, takes its value from the fold model that was trained without its query.

`tests/eval/check_crossfit.py` assembles a generated cross-fit for all three tasks, and a second repetition's for one of them, checks each assembled value against the run that should have produced it, and holds one refused case per check above.

**How a reader tells the two kinds apart.** An assembled directory's record has `population` `annotated` or `corpus` like a single model's, plus **`cross_fitted: true`**, `rep`, `fold_run_ids`, `folds_sha256`, `k`, `seed`, `config_sha256` and a `shares` list; its `evaluator_run_id` is the cross-fit's id, `<t>-crossfit-rep<r>-s<seed>-c<hash>`, which names no training run. `ec.is_cross_fitted(record)` is the one test, on the field and never on the directory name, and every reader of `prediction_outputs/` has to apply it: a single model's prediction of `annotated` is in-sample for most of those items, and the two must not be taken for one another. `eval-score-synthetic` takes cross-fitted directories only, and single-model ones only with `SINGLE_MODEL=1`; it never falls back from one kind to the other, and a directory named with `--prediction-id` has to be of the kind asked for. Among cross-fitted directories it takes **repetition 0's** - `record["rep"] == 0` is the second half of the test for "the cross-fitted prediction" - and another repetition's only with `REP=<r>`, which also names the output for it (`synthetic_metric_estimates.<population>.rep<r>.csv`), so a secondary repetition's numbers never land in the headline file. Two cross-fits of one task, population and repetition - two seeds, say - are refused as ambiguous, like two evaluators, until one is named.

## The two populations

They answer different questions.

**`annotated`** is the frozen export with the labels stripped - the same rows `eval_metric_estimates.csv` describes, pooled exactly as training pools them, so each synthetic metric reads straight beside its human counterpart. Two things differ from the training staging, both forced. Every label column is dropped, because pragmata's `validate_eval_predict_frame` does not merely ignore the task's labels, it *rejects* them. And rows are reduced to one per item: the export carries one row per annotator, and with the labels gone those are exact duplicates. The grain is the one pragmata consolidates to anyway, so this removes redundancy, not population - landing on the same 1,561 / 447 / 713 items `eval-train-seqlen` reports.

**`corpus`** is the curated corpus, `data/publikationsbot/*_combined.curated.jsonl` - a superset of what was ever annotated. Its text columns are built by pragmata's own import code, so they match the Argilla fields exactly: retrieval pairs the query with each *chunk's* text, grounding pairs the answer with `context_set`, generation pairs the query with the answer. Note `context_set` is a field of the import record carried through verbatim, not assembled from the chunk texts.

Record identity comes from pragmata's own deriving function, so a corpus row and the export row for the same pair carry the *same* `record_uuid`. That is what makes the two populations comparable, and why corpus retrieval panels are complete by construction - every chunk of a pair is staged, so `--skip-incomplete-panels` has nothing to drop. The population is every curated record satisfying pragmata's import contract, which is the same set that could have been annotated: a record the contract rejects (a query whose retrieval returned no chunks, say) could never have reached Argilla either. Rejects are counted in the sidecar rather than silently dropped, and a file of nothing but rejects is fatal.

**`fold`** is the annotated population cut by the [fold assignment](#cross-fitting-folds): `POPULATION=fold FOLD=<k>` stages the items of fold k of one repetition (`REP=<r>`, default 0), identically shaped, so the K fold populations of a repetition partition `annotated` exactly. **`corpus-fold`** is the same cut of the corpus. Each is predicted only by the run that held that fold out - see [training and predicting one fold](#training-and-predicting-one-fold).

A further population, **`testsplit`**, is not staged by `eval-predict-inputs`: `evaluator_report.py calibration` stages one per run from that run's own held-out split, which is a property of a training run rather than of the corpus. `make eval-predict POPULATION=testsplit` accepts it so the pass can be repeated by hand, but `RUN_ID` must then name the run the split came from - predicting it with a different evaluator would fill that evaluator's directory with another run's calibration data.

## Where prediction output lands, and why it is moved

**tlmtc names its prediction directory after the evaluator run id, and overwrites it** - no refusal, no versioning, no guard. Predicting a second population with the same evaluator silently replaces the first, and `pragmata_predict.meta.json` is rewritten to match, so afterwards nothing on disk says which population the numbers describe.

So `eval-predict` **moves** a completed run's output to `data/eval/prediction_outputs/<run_id>-<population>/`. The result still scores: `eval score --prediction-id X` resolves the meta file by directory name alone and never checks it against the `run_id` recorded inside, so that field keeps naming the *evaluator*. tlmtc's own output directory is cleaned *before* a run rather than after, so a leftover `prediction_outputs/<run_id>/` can only be an interrupted run; a completed one always moves. Re-predicting the same (evaluator, population) needs `--overwrite`.

## Getting the data in and out

The transport is the [Blob pipe](data-transport.md); this stage adds one prefix, `publikationsbot/`. Do this before the run order below - the corpus population will not stage without it.

**The corpus population needs the curated corpus**, which is produced on the CPU box and is not part of the frozen export, so it travels separately:

```bash
make transfer-push SRC=data/publikationsbot PREFIX=publikationsbot   # CPU box
make transfer-pull PREFIX=publikationsbot                            # GPU box, +verify
```

`eval-predict-inputs POPULATION=corpus` looks in `data/publikationsbot/` first and falls back to `data/transfer/publikationsbot/`, saying which it settled on - the same two-place rule training applies to the export tree. `CORPUS_DIR=` overrides both, and an explicitly named directory is never silently substituted.

**Push the checkpoints and predictions off the box before it is torn down.** Not optional housekeeping: everything else is reproducible from pinned inputs and code, but checkpoints are not - and the runs behind the report's own numbers were never pushed, and went with the container.

```bash
make transfer-push SRC=data/eval/train_outputs      PREFIX=checkpoints
make transfer-push SRC=data/eval/prediction_outputs PREFIX=predictions
```

**A pulled tree cannot be consumed where it lands.** `sync.sh` refuses any destination escaping `data/transfer/`, while pragmata resolves evaluator runs and `--prediction-id` under `data/eval/`, so both trees have to be copied across after verifying, before `eval-score-synthetic` or `eval-model-metrics` can read them:

```bash
make transfer-pull PREFIX=checkpoints && cp -a data/transfer/checkpoints/.  data/eval/train_outputs/
make transfer-pull PREFIX=predictions && cp -a data/transfer/predictions/. data/eval/prediction_outputs/
```

This does not break the [ownership rule](report-deliverables.md#where-files-go-dataeval-vs-dataeval-inputs): these files *were* written by pragmata, on the other box.

## Run order

```bash
make transfer-pull PREFIX=exports-frozen/<FREEZE_DATE>  # if the tree is not already local
make eval-train-inputs                                 # -> data/eval-inputs/training/
make eval-train-seqlen                                 # confirm the truncation picture holds

export PY=$HOME/train-venv/bin/python                  # GPU container, from here down
make eval-train TASK=retrieval PY=$PY                  # then grounding, generation

make eval-predict-inputs POPULATION=annotated          # CPU-only, either box
make eval-predict-inputs POPULATION=corpus             # pull the curated corpus first (above)
make eval-predict TASK=retrieval  POPULATION=annotated RUN_ID=<retrieval-run>  PY=$PY
make eval-predict TASK=grounding  POPULATION=annotated RUN_ID=<grounding-run>  PY=$PY BATCH_SIZE=4
make eval-predict TASK=generation POPULATION=annotated RUN_ID=<generation-run> PY=$PY
# ...and the same three with POPULATION=corpus
make eval-model-calibration PY=$PY                     # re-predicts each run's own test split

# back on the CPU box from here down - scoring needs the workspace venv and PRAGMATA_EVAL_SRC
make eval-model-metrics                                # evaluator_metrics.csv
make eval-score-synthetic POPULATION=annotated SINGLE_MODEL=1   # one evaluator's prediction, by name
make eval-score-synthetic POPULATION=corpus    SINGLE_MODEL=1
```

The cross-fit replaces the single-split lines with one pass per fold. The assignment is built once and committed; a fold then needs:

```bash
make eval-folds                                        # once, on the pinned freeze; commit configs/eval/folds/
make eval-train-inputs FOLD=0                          # CPU-only; REP=0, the primary repetition
make eval-predict-inputs POPULATION=fold FOLD=0        # CPU-only; REP=0 likewise
make eval-train   TASK=retrieval FOLD=0 PY=$PY         # -> train_outputs/retrieval-rep0-fold0-s42-c<hash>/
make eval-predict TASK=retrieval POPULATION=fold FOLD=0 PY=$PY   # no RUN_ID: it is derived
make eval-predict-inputs POPULATION=corpus-fold FOLD=0 # CPU-only; fold 0's share of the corpus
make eval-predict TASK=retrieval POPULATION=corpus-fold FOLD=0 PY=$PY # -> <run_id>-corpus-fold/
# ...grounding and generation, then FOLD=1..4; then the same with REP=1 and REP=2 (seeds 43, 44)

make eval-predict-inputs POPULATION=annotated          # the whole populations, to check the shares against
make eval-predict-inputs POPULATION=corpus
make eval-crossfit-assemble TASK=retrieval             # -> retrieval-crossfit-rep0-s42-c<hash>-annotated/ and -corpus/
make eval-score-synthetic POPULATION=annotated         # scores the cross-fitted directories of repetition 0
make eval-score-synthetic POPULATION=corpus
# the other repetitions, for the spread: REP=1 and REP=2 on both targets
make eval-crossfit-assemble TASK=retrieval REP=1       # -> retrieval-crossfit-rep1-s43-c<hash>-...
make eval-score-synthetic POPULATION=annotated REP=1   # -> synthetic_metric_estimates.annotated.rep1.csv
```

`eval-score-synthetic` scores the primary repetition's cross-fitted prediction unless told otherwise, which is why the single-split block above passes `SINGLE_MODEL=1`. The same goes for the umbrella: `make eval-deliverables` scores the cross-fitted `annotated` prediction, and `make eval-deliverables SINGLE_MODEL=1` the single evaluators'.

Only the GPU lines need `PY=`. `RUN_ID` is optional, but treat it as required: omitted, the script resolves the latest single-model evaluator for the task (never a fold run), prints that it did, and records it - right for a scratch run, wrong for a published one, because "latest" is a property of the box rather than of the numbers. Pass it for anything whose output leaves the machine.

## Provenance and the freshness rule

Each stage writes two records, one per side of the staging boundary, and the input-side one is **checked** rather than merely written.

**The staged CSV** ships a `.provenance.json` naming its inputs, what was filtered or dropped, and `output_sha256` - the CSV's own bytes. Training's names the freeze date and the programmes that contributed rows; prediction's names the population, the grain, and the label columns it dropped. `eval-train` and `eval-predict` both refuse to start unless that record is present and matches the CSV on disk. `POPULATION=testsplit` requires it to name the evaluator run being applied.

**The freeze stamp, and exactly what is checked.** Everything pooled from an export tree records four fields about that tree: `freeze_date`, `canonical_freeze`, `exports` and `export_sha256`. The date is the pinned one **only** when the tree is the pinned freeze - `data/annotation/exports-frozen/<FREEZE_DATE>/` or its pulled copy under `data/transfer/`; a tree named with `EXPORTS=` is stamped `freeze_date: null`, `canonical_freeze: false`. `export_sha256` is one hash over every pooled `<programme>/<task>.csv`.

| Check | Applied by | To |
|---|---|---|
| the stamp says `canonical_freeze: true` and names the date `configs/eval/freeze.conf` pins now | `eval-train`, `eval-train-seqlen`, `eval-predict` | every training input; `POPULATION=annotated`, `fold`, `corpus-fold` |
| the assignment was built from this export, by `export_sha256` | `eval-train-inputs FOLD=`, `eval-predict-inputs POPULATION=fold` | the tree being staged against the hash in `folds.csv.provenance.json` |
| the file is for this fold of this repetition and its assignment has not been rebuilt since | `eval-train FOLD=`, `eval-predict POPULATION=fold\|corpus-fold` | the repetition, the fold and `folds_sha256` in the sidecar against what was asked for and the assignment on disk |
| the run was trained on this export, under this assignment, without this fold of this repetition | `eval-predict POPULATION=fold\|corpus-fold` | the repetition, the fold, `folds_sha256` and `export_sha256` in the run's training record against the staged file's |
| the held-out file and the training CSV were cut by the same assignment | `eval-train FOLD=` | the pair |

The first check is why the pin cannot move while a stale CSV is silently trained or predicted on. A file staged from any other tree fails it, and `NONCANONICAL=1` is the explicit way through for development: the null freeze date then travels into the run's `train_provenance.workspace.json` and the prediction's record. Three limits, stated because the table could be read as more than it is:

- "The pinned freeze" is decided by **where the tree is and what it is called**, not by its content. Nothing committed pins the freeze's bytes except the fold assignment's `export_sha256`. So the fold targets compare content, and the single-split targets compare path and date only.
- A `corpus-fold` share has no export of its own. It carries the stamp of the **assignment** that cut it - the export that assignment was built from - and is held to the pin through that.
- The whole `corpus` population has no freeze and no freeze check; its provenance is the per-source hashes described next.

A fold run's `train_provenance.workspace.json` carries the stamp, the repetition and its seed, the fold, K, the assignment by path and `folds_sha256`, the seed trained at, the configuration hash, and the held-out file with its sha256.

The corpus population has no freeze, so its record carries the equivalent: each source JSONL's `sha256` beside the pin for it in [`reproducibility/2026-07-01-annotation-curation/pins.sha256`](../reproducibility/2026-07-01-annotation-curation/pins.sha256), and the comparison outcome. That outcome is recorded **either way** - a match means the predicted population is the corpus the annotations were drawn from, a mismatch means it is not, and both are facts the numbers rest on. `pin_sha256: null` is a third case: the bundle names no pin for that file.

**The run output** then gets a `train_provenance.workspace.json` or `predict_provenance.workspace.json` in its own directory, so the record travels with the run when it is pushed off the box. Both name the workspace git sha and dirty flag, the resolved pragmata eval source, and the staged CSV with its sha256; training adds the freeze date and the full merged configuration, prediction adds the evaluator run and whether it was given or resolved, the resolved `predict_kwargs`, and the evaluator's `label_names`.

> NB: the `.meta.json` files pragmata and tlmtc already write cover the model side, not this one - `run_id`, task, timestamp, checkpoint, sequence length, label names, threshold type. None names which CSV, which freeze, or which commit of this workspace produced the metrics.

## Reading the numbers

Every column is defined in the [data dictionary](data-dictionary.md). What the numbers *mean* is here.

### The synthetic estimates

`make eval-score-synthetic` is the twin of `make eval-score-human`: same CLI, same eval pin, same row-building code, so `synthetic_metric_estimates.<population>.csv` is column-for-column comparable with `eval_metric_estimates.csv` - minus the four `alpha_*` columns, plus `evaluator_run_id`, `prediction_id` and `population`. The `alpha_*` columns are absent by definition, not by omission: a prediction has one label per item and no annotator disagreement to measure. What replaces them is the evaluator's own quality, in `evaluator_metrics.csv`.

**Read the two files together.** A corpus rate produced by a model whose AUC is near chance is not a measurement. The intervals here cover sampling uncertainty over queries *only* - they say nothing about the evaluator being wrong, which is the dominant source of error for two of the three tasks.

- **Cross-fitted or single-model.** The file's `evaluator_run_id` says which: `<task>-crossfit-rep<r>-...` for a prediction assembled from the K fold runs of repetition r ([above](#assembling-the-cross-fitted-prediction)), a training run's id for one evaluator's. The next point is about the second kind only - in a cross-fitted `annotated` prediction no item was predicted by a model trained on it, though the [configuration was chosen with those items in view](#training-and-predicting-one-fold).
- **`annotated` is largely in-sample for a single model.** Each evaluator's train and validation splits are roughly three quarters of exactly these items (retrieval 1,152 of 1,561; grounding 335 of 447; generation 530 of 713), so an estimate here is optimistic about the evaluator by an unknown amount. It is the right population for "does the evaluator reproduce the human metric" and the wrong one for "how good is the evaluator".
- **`corpus` is corpus scale with no human baseline at all**, and for grounding and generation it carries the evaluator-quality caveat in full: generation's evaluator shows majority-class collapse on its two highest-prevalence labels (F1 0.93 against an AUC of 0.53), and grounding's is directional at best on two of its three trained labels. Read those rates as an indication of what a better evaluator would be measuring.
- **Retrieval's `n` differs sharply between the two populations.** `--skip-incomplete-panels` drops 283 of 464 panels on `annotated`, exactly as for the human run, because annotation coverage is partial; corpus panels are complete by construction, so a corpus run drops none. The two `n` are not comparable without reading `n_panels_skipped` beside them.
- **Grounding rows are always `n = 0`.** Its evaluator trains fewer than its five labels ([above](#training)) and pragmata's grounding score schema requires all five, built from the label map at import time, so the narrowing that makes training possible cannot reach it. The scorer checks the header up front and writes explicit `n = 0` rows with `status = evaluator_labels_incomplete`, rather than letting the CLI reject the frame with what reads like a staging bug. Inventing the missing columns would be fabricating labels. The fix is more negative grounding annotation, not more pipeline.

### The evaluator metrics

`evaluator_metrics.csv` describes the **models**, on each run's own held-out test split - 409 / 112 / 183 rows for retrieval / grounding / generation. It reads only what a completed run left on disk, so it needs neither a GPU nor pragmata. Accuracy is not persisted by tlmtc and is derived from the metrics that are; the derivation and the check that keeps it honest are in the [dictionary](data-dictionary.md#evaluator_metricscsv).

- **Trust `roc_auc` over `f1`/`precision`/`recall`.** It is threshold-independent where the others all depend on the run's decision threshold.
- **`accuracy` is a weak summary on skewed labels, and most of these are skewed.** `generation/response_on_topic` has a true prevalence of 0.93, so always predicting positive scores 0.93; its AUC is 0.53.
- **`n` is small.** 112 grounding test rows means one flipped prediction moves a rate by ~0.9 points, and the two labels with 2-4 test positives move AUC by 0.2-0.3. Directional at best.
- **These are the evaluator's metrics, not the corpus's.** Nothing here describes the publikationsbot; it describes how well a model reproduces human labels on held-out annotated data.

### The calibration curve

`evaluator_calibration.csv` is one row per task × label × probability bin, on the same held-out splits. It needs per-item probabilities, which no training artifact holds, so it re-applies each run to its own test split *through the same prediction plumbing everything else uses* - staged input, freshness sidecar, population-named output directory. That reuse is the point: the probabilities behind the CSV are produced the way the published predictions are, not by a private code path that could drift. They are joined back to the held-out labels on a carried row index rather than zipped by position, and the join is checked to cover every test row exactly once.

- **`n` is the first column to read, not the last.** Retrieval's bins hold 9-70 rows (median 41.5), which supports a curve; grounding's one usable label spreads 112 rows over ten bins with seven holding 1-3 (median 3), which does not. A `frac_true` computed on 3 rows can take only four values. Read bins under roughly 20 rows as part of a trend, never individually.
- **Empty bins are skipped, not written as zeros** - a row of zeros would read as "right 0% of the time here", where an absent row is the absence of evidence it is. So a label whose predictions never leave the bottom bin has exactly one row, which is what majority-class collapse looks like and is itself the finding.
- **Calibration is a property of the scores, not of the decision.** A well-calibrated model can still have a badly chosen threshold, and vice versa.

## What is not done

- The transfer-pull-then-copy step above is manual, for both `predictions/` and `checkpoints/`.
- Nothing compares the two `synthetic_metric_estimates.*.csv` against `eval_metric_estimates.csv` automatically; that comparison, and the report it goes into, live in the private report repository.
- Corpus prevalence for grounding is not produced by any route. The scoring path refuses it for the reason above, and computing it directly from `predictions.csv` was deliberately not done: it would produce a number the score CLI would not, from a code path nothing else uses, for a part of the five labels the taxonomy asks about.
