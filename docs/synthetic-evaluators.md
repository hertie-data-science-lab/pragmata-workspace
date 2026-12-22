# Synthetic evaluators

One evaluator per task, fine-tuned on the pooled human annotations, then applied to unlabelled populations. `train_evaluators.py` trains, `predict_evaluators.py` stages and applies, `score_synthetic_predictions.py` and `evaluator_report.py` turn the output into [deliverables](report-deliverables.md).

Per-task configuration lives in [`configs/eval/training/`](../configs/eval/training/) as a shared `_common.yaml` deep-merged with one file per task, the same shape as `querygen_specs/_runtime.yaml`. The training and prediction runs themselves need the GPU host, whose dependencies are deliberately outside this workspace's lock - see [below](#the-gpu-training-environment-and-why-the-workspace-venv-cannot-train).

| Target | Does | Where it runs |
|---|---|---|
| `make eval-train-inputs` | pools the frozen export into `data/eval-inputs/training/<task>.csv` | either box, CPU-only |
| `make eval-train-seqlen` | reports how much of each task's input the default sequence length truncates | either box, CPU-only |
| `make eval-train TASK=<task>` | trains one evaluator into `data/eval/train_outputs/<run_id>/` | GPU host |
| `make eval-predict-inputs POPULATION=<p>` | stages the unlabelled per-task CSVs into `data/eval-inputs/predict/<p>/` | either box, CPU-only |
| `make eval-predict TASK=<t> POPULATION=<p> RUN_ID=<id>` | applies one evaluator into `data/eval/prediction_outputs/<run_id>-<p>/` | GPU host |
| `make eval-judge TASK=<t> POPULATION=<p> JUDGE=<j>` | labels the same staged items with an LLM judge into `data/eval/prediction_outputs/<judge_id>-<t>-<p>/` - see [The LLM judge](#the-llm-judge) | any box with the workspace venv and a route to the judge's endpoint |
| `make eval-score-synthetic POPULATION=<p>` | `synthetic_metric_estimates.<p>.csv` | CPU box - it scores through the eval pin, so it needs the workspace venv and `PRAGMATA_EVAL_SRC` |
| `make eval-model-metrics` | `evaluator_metrics.csv` | either box, CPU-only |
| `make eval-model-calibration` | `evaluator_calibration.csv` - re-predicts, so it needs a GPU | GPU host |

The fine-tuning itself is done by `tlmtc`, the library pragmata's eval module wraps; it comes up throughout, mostly where its defaults had to be overridden.

**Prediction has no YAML configs.** Training's parameters are committed as data because they are pins behind published numbers; prediction's two choices - which population, which evaluator run - are CLI arguments.

## The GPU training environment, and why the workspace venv cannot train

Two things are pinned separately, for different reasons.

**The pragmata source** is the third of the [three pins](report-deliverables.md#the-three-pins). `PRAGMATA_EVAL_SRC` in `.env` points at a checkout that the script puts first on `sys.path`, shadowing the installed annotation pragmata - which for the pilot is a frozen demo commit with no eval module at all. The script tries a plain `import pragmata.api.eval` first and only falls back to the checkout when that finds no eval module, printing which one answered, so a run log names the commit it trained against.

**The training extra is not in `uv.lock`, and the workspace venv cannot train.** The lock resolves `torch 2.12.0+cu130`, needing CUDA 13, while Hertie's `ds01` host caps at CUDA 12.2 on its driver (535.309.01) - so training runs in a container, not on the host. Create the container with the workspace mounted, then build the training environment by running the installs from *outside* `/workspace`. Inside it, uv picks up this repo's `pyproject.toml`, whose `constraint-dependencies` pin of `torch==2.12.0` makes the resolution fail. The full transitive pin set is [`configs/eval/train-requirements.txt`](../configs/eval/train-requirements.txt).

Inside the container `.venv/bin/python` is the *host's* venv and cannot train, so point the targets at the training venv per run:

```bash
container-attach pragmata-eval-train
cd /workspace
make eval-train TASK=retrieval PY=$HOME/train-venv/bin/python
```

`PRAGMATA_EVAL_SRC` is neither needed nor present in the container - it is not under `/workspace`, and only the workspace is mounted. It does not have to be: the training venv installs `pragmata[eval]` at the eval pin, which `train-requirements.txt` pins by commit, so there is one pragmata and nothing to shadow.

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

**What the configuration rests on.** The base model is `jhu-clsp/mmBERT-base`, pinned explicitly rather than left to pragmata's default: it beat `answerdotai/ModernBERT-base` on every task tested, and the exports are substantially German, which is why a multilingual base wins. Grounding trains **three of its five labels** - `support_present` and `source_cited` have too few negative items for any split to give tlmtc full class support. That narrowing is what makes grounding trainable, and also what stops its predictions being scorable ([below](#the-synthetic-estimates)).

## The two populations

They answer different questions.

**`annotated`** is the frozen export with the labels stripped - the same rows `eval_metric_estimates.csv` describes, pooled exactly as training pools them, so each synthetic metric reads straight beside its human counterpart. Two things differ from the training staging, both forced. Every label column is dropped, because pragmata's `validate_eval_predict_frame` does not merely ignore the task's labels, it *rejects* them. And rows are reduced to one per item: the export carries one row per annotator, and with the labels gone those are exact duplicates. The grain is the one pragmata consolidates to anyway, so this removes redundancy, not population - landing on the same 1,561 / 447 / 713 items `eval-train-seqlen` reports.

**`corpus`** is the curated corpus, `data/publikationsbot/*_combined.curated.jsonl` - a superset of what was ever annotated. Its text columns are built by pragmata's own import code, so they match the Argilla fields exactly: retrieval pairs the query with each *chunk's* text, grounding pairs the answer with `context_set`, generation pairs the query with the answer. Note `context_set` is a field of the import record carried through verbatim, not assembled from the chunk texts.

Record identity comes from pragmata's own deriving function, so a corpus row and the export row for the same pair carry the *same* `record_uuid`. That is what makes the two populations comparable, and why corpus retrieval panels are complete by construction - every chunk of a pair is staged, so `--skip-incomplete-panels` has nothing to drop. The population is every curated record satisfying pragmata's import contract, which is the same set that could have been annotated: a record the contract rejects (a query whose retrieval returned no chunks, say) could never have reached Argilla either. Rejects are counted in the sidecar rather than silently dropped, and a file of nothing but rejects is fatal.

A third population, **`testsplit`**, is not staged by `eval-predict-inputs`: `evaluator_report.py calibration` stages one per run from that run's own held-out split, which is a property of a training run rather than of the corpus. `make eval-predict POPULATION=testsplit` accepts it so the pass can be repeated by hand, but `RUN_ID` must then name the run the split came from - predicting it with a different evaluator would fill that evaluator's directory with another run's calibration data.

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
make eval-score-synthetic POPULATION=annotated
make eval-score-synthetic POPULATION=corpus
```

Only the GPU lines need `PY=`. `RUN_ID` is optional, but treat it as required: omitted, the script resolves the latest evaluator for the task, prints that it did, and records it - right for a scratch run, wrong for a published one, because "latest" is a property of the box rather than of the numbers. Pass it for anything whose output leaves the machine.

## Provenance and the freshness rule

Each stage writes two records, one per side of the staging boundary, and the input-side one is **checked** rather than merely written.

**The staged CSV** ships a `.provenance.json` naming its inputs, what was filtered or dropped, and `output_sha256` - the CSV's own bytes. Training's names the freeze date and the programmes that contributed rows; prediction's names the population, the grain, and the label columns it dropped. `eval-train` and `eval-predict` both refuse to start unless that record is present and matches the CSV on disk. `eval-train`, `eval-train-seqlen` and `eval-predict POPULATION=annotated` additionally require it to name the freeze `configs/eval/freeze.conf` currently pins: without that the pin could move while a stale CSV is silently predicted on, since nothing downstream re-reads where the staged rows came from. `POPULATION=testsplit` requires it to name the evaluator run being applied.

The corpus population has no freeze, so its record carries the equivalent: each source JSONL's `sha256` beside the pin for it in [`reproducibility/2026-07-01-annotation-curation/pins.sha256`](../reproducibility/2026-07-01-annotation-curation/pins.sha256), and the comparison outcome. That outcome is recorded **either way** - a match means the predicted population is the corpus the annotations were drawn from, a mismatch means it is not, and both are facts the numbers rest on. `pin_sha256: null` is a third case: the bundle names no pin for that file.

**The run output** then gets a `train_provenance.workspace.json` or `predict_provenance.workspace.json` in its own directory, so the record travels with the run when it is pushed off the box. Both name the workspace git sha and dirty flag, the resolved pragmata eval source, and the staged CSV with its sha256; training adds the freeze date and the full merged configuration, prediction adds the evaluator run and whether it was given or resolved, the resolved `predict_kwargs`, and the evaluator's `label_names`.

> NB: the `.meta.json` files pragmata and tlmtc already write cover the model side, not this one - `run_id`, task, timestamp, checkpoint, sequence length, label names, threshold type. None names which CSV, which freeze, or which commit of this workspace produced the metrics.

## Reading the numbers

Every column is defined in the [data dictionary](data-dictionary.md). What the numbers *mean* is here.

### The synthetic estimates

`make eval-score-synthetic` is the twin of `make eval-score-human`: same CLI, same eval pin, same row-building code, so `synthetic_metric_estimates.<population>.csv` is column-for-column comparable with `eval_metric_estimates.csv` - minus the four `alpha_*` columns, plus `evaluator_run_id`, `prediction_id` and `population`. The `alpha_*` columns are absent by definition, not by omission: a prediction has one label per item and no annotator disagreement to measure. What replaces them is the evaluator's own quality, in `evaluator_metrics.csv`.

**Read the two files together.** A corpus rate produced by a model whose AUC is near chance is not a measurement. The intervals here cover sampling uncertainty over queries *only* - they say nothing about the evaluator being wrong, which is the dominant source of error for two of the three tasks.

- **`annotated` is largely in-sample.** Each evaluator's train and validation splits are roughly three quarters of exactly these items (retrieval 1,152 of 1,561; grounding 335 of 447; generation 530 of 713), so an estimate here is optimistic about the evaluator by an unknown amount. It is the right population for "does the evaluator reproduce the human metric" and the wrong one for "how good is the evaluator".
- **`corpus` is corpus scale with no human baseline at all**, and for grounding and generation it carries the evaluator-quality caveat in full: generation's evaluator shows majority-class collapse on its two highest-prevalence labels (F1 0.93 against an AUC of 0.53), and grounding's is directional at best on two of its three trained labels. Read those rates as an indication of what a better evaluator would be measuring.
- **Retrieval's `n` differs sharply between the two populations.** `--skip-incomplete-panels` drops 283 of 464 panels on `annotated`, exactly as for the human run, because annotation coverage is partial; corpus panels are complete by construction, so a corpus run drops none. The two `n` are not comparable without reading `n_panels_skipped` beside them.
- **Grounding rows are always `n = 0`.** Its evaluator trains three of five labels ([above](#training)) and pragmata's grounding score schema requires all five, built from the label map at import time, so the narrowing that makes training possible cannot reach it. The scorer checks the header up front and writes explicit `n = 0` rows with `status = evaluator_labels_incomplete`, rather than letting the CLI reject the frame with what reads like a staging bug. Inventing the two missing columns would be fabricating labels. The fix is more negative grounding annotation, not more pipeline.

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

## The LLM judge

A quick, well-specified baseline for the fine-tuned evaluators: a general-purpose model labels **the same staged items**, prompted with **the task's own written specification** - the two guideline documents and the question wording of the annotation UI. `judge_evaluators.py` reads the per-task CSVs `eval-predict-inputs` stages - through the same freshness guard `eval-predict` applies - sends one request per label of each item, and files the answers in the layout `eval score --prediction-id` reads, so a judge is scored by the path that scores an evaluator. It lives entirely in this workspace; nothing is added to pragmata.

### Judges and variants

[`configs/eval/judge/`](../configs/eval/judge/) holds pins, like `configs/eval/training/`:

- **`_reference.yaml`** - the configuration every judge shares: zero-shot, primary content only, reasoning off, one label per request, temperature 0, a fixed seed. Several judges are reported side by side, so what must be equal between them is stated once.
- **one YAML per judge** (`open-mid`, `open-large`, `hosted-a`, `hosted-b`), deep-merged over the reference and carrying only what names the model and its endpoint: the model id, how it is served, and the *names* of the environment variables holding the base URL and API key. The model ids are placeholders until confirmed, and a run refuses to call anything while one is.
- **`_variants.yaml`** - named variants that each change one thing and apply to any judge: `few-shot`, `reasoning`, `full-record`, `no-constraints`, `joint`. They combine (`VARIANT="few-shot reasoning"`), and two that set the same key differently are refused.
- **`prompt.de.yaml`** and **`few_shot_ids.yaml`** - the German scaffold and the few-shot examples, below.

A run is identified by its **judge id**, `judge-<name>-<variants>` or `judge-<name>-reference`, which names its output and is what `eval-score-synthetic JUDGE=` takes.

### What the judge is told

A baseline is only useful if it is well specified and can be rebuilt, so the prompt is assembled from the task's written specification and almost none of it is written here. In the order the judge reads it:

1. **The two guideline documents, verbatim and whole** - `docs/annotation-guidelines/intro-2026-05-15.md` and `faq-2026-06-09.md`, read from disk at run time (`GUIDELINES=` names another copy). Both are in every prompt, parts about other tasks included: nothing is selected or cut, so there is no editorial step to reproduce.
2. **The question wordings, field labels and Ja/Nein options of the German annotation UI**, in UI order, imported from the annotation-pin pragmata installed in the venv (`pragmata.core.annotation.locales`) - not transcribed. Each question is listed with its answer field, which is the label's identifier (`topically_relevant`, `evidence_sufficient`, ...), so a reply maps to labels without a translation step. The script refuses to run if the installed pragmata is not the commit `pyproject.toml` pins, so the training venv's eval-pin wording cannot stand in for it.
3. **One context paragraph**: what the Publikationsbot is, who uses it, and that each item belongs to a programme area. The programme itself is given with each item, from the staged CSV's `source_domain` and the written-out name in the programme's querygen spec.
4. **Mechanics**: the item's fields under their UI labels, the JSON answer format, and one line naming what the specification refers to and the judge is not shown - the figures, the introductory meeting, and **for every task, in the same form,** the further field the UI offered collapsed beneath the two primary ones (the generated answer for retrieval, the query for grounding, the context set for generation).

The opening says what the task is and that these materials follow. It states no precedence between them.

Points 3 and 4 are the scaffold in `prompt.de.yaml`. **It carries no label definitions, clarifications or examples of our own**: what a label means comes from points 1 and 2 only, so each label has one definition, and every sentence of a prompt traces to a pinned source - a document with a hash, the UI catalogue of a pinned commit, or the scaffold file. A sharper definition written into the scaffold would be a different, and legitimate, experiment; it would not be this baseline. `tests/eval/check_judge_prompt.py` holds the rule in place structurally: it removes everything the prompt was assembled from and fails if any text is left over.

**One label per request is the reference.** Every request carries the same system prompt, with all of the task's questions listed, and the item; the last line of the request then names the one question to answer, exactly as it is listed, and the answer object has that one field. The reason is the probability, not the answer: when all labels are written in one sequence, each label's P(yes) is conditional on the answers already written before it, which is not the marginal a classifier head produces and the fine-tuned evaluators report. It costs as many requests as the task has labels. Because the question comes last, the requests of one item share everything before it - system prompt and item text - and are sent together, so a server-side prefix cache (vLLM's is on by default) can reuse that prefix rather than recompute it. An item is answered only if every one of its labels was; the answers that did arrive stay cached and a re-run asks only for the rest.

**Joint** (variant `joint`) asks for all of an item's labels in one request and one answer object, in UI order: a fifth to a third of the requests, and probabilities that are conditional on the answers before them. What is filed has the same one-row-per-item layout either way.

**The logical-constraint hints are shown by default** (`show_constraints`, variant `no-constraints`). The annotation-pin pragmata wires a constraints widget into every task's Argilla dataset, with severity `warn` for all four constraints in every `configs/annotation/domains/*.yaml`. It was reactive: an annotator saw a hint - in English - only once their own answers contained the combination it concerns. The prompt says exactly that and quotes the widget's messages, imported from the package. They are part of the task as the UI shipped it; the switch exists to measure what telling the judge all of them up front contributes.

**Few-shot** (variant `few-shot`) prepends the items named in `few_shot_ids.yaml`, rendered exactly as the judged item is, each with the human answers to all of the task's questions as one JSON object. Text and labels come from the export tree, and every annotator of an example must have given the same answers, so no consolidation rule decides what the judge is shown as correct. An example is never judged, and so never scored - which for retrieval makes its panel incomplete, so `--skip-incomplete-panels` drops that query.

**Reasoning** (variant `reasoning`) puts a free-text field first in the answer object - before the single label of each request, or before all of them under `joint` - so the model writes its reasoning before it commits to a label. That is portable across endpoints. A model's *native* thinking mode is a different thing and is set per judge through `extra_body`, because the argument that controls it differs by model.

**Full record** (variant `full-record`) adds each task's supporting field, the one the UI offered collapsed - the generated answer for retrieval, the query for grounding, the context set for generation - under its UI label and marked as supporting context. Neither the annotation export nor a task's own staged CSV carries that field. The staged **`corpus` population** does, one task over, because it is built from the curated records that hold query, answer and context set together: the field is joined from it by `record_uuid`, which pragmata derives from exactly those contents, so a match is itself the evidence that the field belongs to the item. It therefore needs `make eval-predict-inputs POPULATION=corpus` to have run, for either population, and reads that CSV through the same freshness guard. An item with no corpus record stops the run rather than being judged without the field. Combined with `few-shot`, the examples get their supporting field the same way.

### Answers and scores

Each request asks for one JSON object under a schema: the one label asked for (or, under `joint`, every label in UI order), each `"Ja"` or `"Nein"`. A reply that is not exactly that object is asked for again, and after `max_attempts` is recorded as a **failure row** - never repaired, never guessed, never dropped.

A reply with a field given twice is malformed too: two answers to one question, where a JSON parser would quietly keep the last.

**P(yes) is a token probability or it is absent.** With token logprobs requested, the score for a label is `p(yes) / (p(yes) + p(no))` over the alternatives the endpoint returned at the token where that answer begins. An alternative counts for an answer only if it can be the start of exactly that answer - a prefix of `Ja"` or `Nein"`, after the same lead-in the generated token has - so `Ne` and `N` both count for "Nein", `Ja` and `J` both for "Ja", and `Jahr` or `ja` for neither. The alternatives are mutually exclusive next tokens, so each is counted once. Where an endpoint returns no logprobs the run writes predictions only, and the record says which case applied (`token_logprobs`, `token_logprobs_partial`, `absent_endpoint_returned_no_logprobs`, `not_requested`). A confidence the model reports about itself is never substituted: the AUC of a judge without logprobs stays blank.

Three things about that number are deliberate:

- **One-sided is blank, never 1.0 or 0.0.** If only one answer has any mass among the returned alternatives - none were returned, or the other answer fell outside the top-k - the true value is short of the endpoint by an unknown amount, and the cell stays empty. The run counts these (`label_probabilities_unreadable_by_reason`: `one_sided`, `answer_token_mismatch`, `position_not_found`). Blanks are not missing at random - they are the answers the model was surest of - so a blank share that is not small has to be reported beside any AUC computed from the rest.
- **It is reported as read, and the answer is never derived from it.** The answer is what the model generated. An exact 0.5 stays 0.5: half-precision logits tie exactly on a small share of labels (about 0.8% on the first live run), greedy decoding then generates either answer, and neither contradicts the probability. A P(yes) below 0.5 beside a "Ja" is also possible without any error, because greedy decoding picks the likeliest single *token* and "Nein" may be spread over two. The run therefore counts ties (`n_probability_label_ties`, within 0.001 of 0.5) apart from real disagreements (`n_probability_label_disagreements`, with `max_probability_label_disagreement_margin`); only the second, if far from zero or wide, suggests the answer position is being misread.
- **The evidence is kept.** For every label the cache holds the alternatives at the answer's token - token, bytes, logprob, and which one was generated - and P(yes) is recomputed from them each time the cache is read. A changed reading rule, or an audit of one number, needs no second call to the model.

### Running it

```bash
make eval-predict-inputs POPULATION=annotated                             # as for eval-predict
make eval-judge TASK=retrieval POPULATION=annotated JUDGE=open-mid DRY_RUN=1   # prompts + token totals, calls nothing
make eval-judge TASK=retrieval POPULATION=annotated JUDGE=open-mid LIMIT=5     # smoke test, files nothing
make eval-judge TASK=retrieval POPULATION=annotated JUDGE=open-mid             # then grounding, generation
make eval-judge TASK=retrieval POPULATION=annotated JUDGE=open-mid VARIANT=few-shot
make eval-score-synthetic POPULATION=annotated JUDGE=judge-open-mid-reference  # judge_metric_estimates.*.csv
```

It needs the workspace venv and no GPU of its own: a self-hosted judge is served by vLLM on the GPU host and reached over HTTP. The endpoint and key are read from the variables the judge's YAML names (`.env.example` lists them). **A hosted judge sends the staged items to its provider** - the dry run prints the item count, the request count (items times labels in the reference mode) and an approximate token total over all requests first, so the cost and the data leaving the box are both known before the real run.

Requests run with bounded concurrency and retry with backoff. Every finished request - keyed by item and label - is appended to `data/eval-inputs/judge/<judge_id>-<task>-<population>/`, so an interrupted run continues and a re-run asks only for what is missing; failed ones are asked again, and a line cut short by a kill mid-write is dropped with a warning and asked again. That cache records what it was produced under - the configuration, the endpoint's base URL, the prompt, the answer schema, the staged input and the version of the code that locates the answer tokens - and refuses to continue under different ones (`OVERWRITE=1` discards it): the same configuration pointed at another server is another run. A run stops outright on a rejected key or model id, and after ten items in a row that cannot reach the endpoint.

### What a run files

`data/eval/prediction_outputs/<judge_id>-<task>-<population>/` - one directory per task, because pragmata's prediction metadata names a single task:

| File | Holds |
|---|---|
| `predictions.csv` | the answered items in tlmtc's shape: the staged columns with `text`/`text_pair`, then one 0/1 column per label |
| `probabilities.csv` | the same rows and columns, each label column holding P(yes) instead of the answer, or blank where there is none to report - only written where the endpoint returned logprobs |
| `failures.csv` | one row per item without a complete answer: the staged identity columns (`record_uuid`, for retrieval `chunk_id`, `chunk_rank`, `n_retrieved_chunks`, and `source_domain`), then `error_kind`, `error`, `requests`, `raw` (the reply) - `error` and `raw` naming each label whose request failed. Always written |
| `pragmata_predict.meta.json` | what `eval score --prediction-id` resolves the run by |
| `predict_provenance.workspace.json` | the merged judge configuration and its hash, the model id as the endpoint returned it, the hashes of the scaffold, the rendered system prompt, both guideline files, the UI catalogue and the few-shot ids, the staged CSV and its hash, the counts, and the date |

Both CSVs carry each item's keys, so a later comparison can put a judge and an evaluator on the same items: `predictions.csv` and `probabilities.csv` are row-aligned and keyed by `record_uuid` (plus `chunk_id` for retrieval), and `failures.csv` names by the same keys every staged item that is in neither.

Failed items are absent from `predictions.csv` because the score schema admits no blank label. For retrieval that leaves a panel short, and the scorer's own completeness rule then drops the query - read `n_panels_skipped`.

`make eval-score-synthetic JUDGE=<judge_id>` writes `judge_metric_estimates.<population>.<judge_id>.csv`, column for column the evaluators' file. **Grounding scores**: a judge answers all five labels, so the `evaluator_labels_incomplete` path the fine-tuned grounding evaluator takes does not apply. Without `JUDGE=` the target never picks a judge's directory up.

These directories are a deliberate exception to the [ownership rule](report-deliverables.md#where-files-go-dataeval-vs-dataeval-inputs): they sit in pragmata's tree, laid out as its own, precisely so that its scorer reads them, and the workspace record inside says who wrote them.

### What has been verified, and how

`tests/eval/` holds three plain-assert scripts and a local mock server (`check_judge_prompt.py`, `check_judge_client.py`, `check_judge_output.py` - the last scores mock output for all three tasks through the eval pin). The mock derives every answer and its alternatives from the whole prompt, and lays them out to make a wrong reading fail: "Nein" spread over `Ne` and `N` and "Ja" over `Ja` and `J`, an answer generated at under half the mass, exact ties, no alternatives, the other answer outside the top-k, tokens that are neither answer, and four token layouts - two of them the ones the first live vLLM runs showed, including a key split over several tokens.

Two live runs exist, on trial models behind vLLM 0.35.0, both with all labels in one answer (now the `joint` variant): every answer parsed and carried logprobs. One tokenised the answer as `{`, newline, space, ` "`, the key, `":`, ` "`, then `Ja` as one token or `Ne` + `in`; the other as `{`, newline, two spaces, `"`, the key in several tokens, `":`, ` "`, `Ja`. Both offered `Ja`, `J`, `Ne` and `N` as alternatives. Those are the mock's first two layouts. What is still open:

- **The reference mode on a live endpoint.** One label per request has run against the mock only. Whether the server's prefix cache in fact serves the shared prefix shows in its own metrics, not here.

- **Other tokenisers and servers.** The extractor finds each answer in the text the returned tokens spell rather than assuming a tokenisation, but one model's layout is one model's. On any new judge, read the run's counts first: `label_probabilities_unreadable_by_reason` should be near empty, and `n_probability_label_disagreements` near zero with a small margin.
- **Whether the full-record join covers the annotated population.** It was exercised on made-up records only, since the curated corpus was not available. Every annotated item should have a corpus record under the same `record_uuid`; if the curated files changed after the annotation import, some will not, and the run says how many.
- **Whether each hosted endpoint accepts the request as sent** - `response_format` with a JSON schema, `seed`, and for a hosted reasoning model an explicit `temperature`.
- **Token counts and cost.** The dry run's totals use a general-purpose vocabulary, not the judge's own.

## What is not done

- The transfer-pull-then-copy step above is manual, for both `predictions/` and `checkpoints/`.
- The LLM judge's committed model ids are placeholders and its few-shot examples are not chosen - see [What has been verified, and how](#what-has-been-verified-and-how).
- Nothing compares the two `synthetic_metric_estimates.*.csv` against `eval_metric_estimates.csv` automatically; that comparison, and the report it goes into, live in the private report repository.
- Corpus prevalence for grounding is not produced by any route. The scoring path refuses it for the reason above, and computing it directly from `predictions.csv` was deliberately not done: it would produce a number the score CLI would not, from a code path nothing else uses, for three of the five labels the taxonomy asks about.
