# Data dictionary

> **This file is injected into the metric-production pipeline as a schema contract; do not edit w/o editing corresponding pipeline code** - [what breaks](#appendix---what-breaks-if-you-edit-this-file-read-first).

> Here is the canonical record of definitions for the report data CSVs in `reports/eval/<date>/`. Each CSV ships with a `*.provenance.json` naming the code, inputs and parameters it came from; that file pins *this* one by SHA256, so a CSV can always be paired with the schema & definitions that were current when it was written.

## Vocabulary

| Term | Definition |
|---|---|
| **response** | One annotator's submission on one record. A record annotated by three people has three responses. |
| **record** | One annotatable thing: a **chunk** for retrieval, a **query** for grounding and generation. *Completed* means it met its required annotator count. |
| **item** | One record's responses majority-consolidated into a single value per label. 1:1 with annotated records, and the grain eval ingests. pragmata's own code calls this the *scoring unit*. |
| **panel** | Retrieval only: the *k* chunk-records of one query. *Complete* means every chunk in it has a submitted response. |
| **query group** | One query + response across all three tasks: its panel, plus its grounding record and its generation record. |
| **programme / domain** | The same thing. Configs and CLI say domain (`configs/annotation/domains/`, `DOMAIN=`); the CSVs say `programme`. |
| **curated corpus** | The curated set of query-response items the annotation datasets were drawn from (`data/publikationsbot/*_combined.curated.jsonl`). Not to be confused with the **document corpus** - the publikationsbot vector store's publications, which is what `corpus_catalog.csv` describes. Unqualified "corpus" in these CSVs means the curated corpus unless the column is a `corpus_catalog.csv` one. |
| **`annotated`** | A prediction population: the annotated subset of the curated corpus - the frozen export's rows with their labels stripped, so the synthetic metrics describe exactly the items the human metrics do. |
| **`corpus`** | A prediction population: *all* curated query-response items, a superset of `annotated`, most of which was never annotated. The curated corpus, never the document corpus. |

A **query group owns four content artefacts** - the `query`, the bot's `response`, the retrieved `chunks` (each with its own text and rank), and the `context_set` (those chunks rendered as one block) - and each task's records are a *projection* of them, which is why "record" holds different content per task:

```
query group ── query ── response ── chunks (k, each with text + rank) ── context_set
    ├── retrieval:  k records, each = query + ONE chunk's text   (response collapsed)
    ├── grounding:  1 record  = response + the whole context_set   (query collapsed)
    └── generation: 1 record  = query + response                   (context_set collapsed)
```

> Consequence for counting: one query group with k=5 projects into 7 records (1x grounding, 1x generation, 5x retrieval).

**Calibration** records are deliberately overlapped so several annotators see the same thing; they are the only population inter-annotator agreement is computed on. They are *pooled with production* in `annotation_operations.csv` and *kept in* the scored item set (pragmata's majority consolidation coalesces their extra responses into one item, exactly as it does when passing data for training the synthetic evaluators).

**The three tasks.** What the annotator is shown, and the labels they set:

| task | judges | labels |
|---|---|---|
| retrieval | one retrieved chunk against the query | `topically_relevant`, `evidence_sufficient`, `misleading` |
| grounding | the answer against its whole `context_set` | `support_present`, `unsupported_claim_present`, `contradicted_claim_present`, `source_cited`, `fabricated_source` |
| generation | the answer against the query | `proper_action`, `response_on_topic`, `helpful`, `incomplete`, `unsafe_content` |

The full rules are the annotation protocol; these are the column names the exports and every CSV below use.

---

## `annotation_operations.csv`

- **Purpose:** how much annotation happened, and how fast. 
- **Grain:** one row per programme x task; production and calibration pooled, no split.

| Column | Definition |
|---|---|
| `programme` | Programme slug, BSt's domains (e.g. `europas-zukunft`). |
| `task` | `retrieval`, `grounding` or `generation`. |
| `n_records_live` | Records in the live Argilla dataset: one per chunk for retrieval, one per query otherwise. |
| `n_records_completed` | Records that met their required annotator count. 1 for production, 2-3 for calibration (programme-variant). |
| `n_records_pending` | Records not yet completed. |
| `n_responses_submitted` | Individual annotator submissions. |
| `n_items_annotated` | Records with at least one submitted response, i.e. items available to scoring. Always ≤ `n_responses_submitted`. The same count as `n_items` in `annotation_label_summary.csv`, which repeats it per label. |
| `n_annotators` | Distinct annotators who submitted on this programme x task. |
| `n_responses_discarded` | Responses an annotator explicitly discarded. |
| `discard_rate` | `n_responses_discarded` over submitted + discarded. |
| `discard_reason_*` | The four reason codes, counted. Sum to `n_responses_discarded`. |
| `median_gap_s`, `mean_gap_s`, `gap_p25_s`, `gap_p75_s` | Seconds between one annotator's consecutive submissions, pooled across annotators. This data is extracted directly via the live Argilla instance's REST API. |
| `n_gaps_used` | Gaps behind those statistics, after the session-break exclusion (here: >30 mins, but might vary - recorded in `*-provenance.json`'s `session_gap_threshold_s`). |
| `n_panels` | Retrieval only: panels imported, from the export's own `completeness_summary`. Blank elsewhere. |
| `n_panels_complete` | Retrieval only: panels where every chunk has a submitted response. Blank elsewhere. |

**Caveats.**

- The gap columns come from the REST API because the export cannot supply them: its `created_at` is the *record's* `updated_at`, identical across a record's annotators. Excluding breaks (overnight, lunch) means these describe active pace, not elapsed time.

## `annotation_label_summary.csv`

- **Purpose:** per-label prevalence and reliability. 
- **Grain:** one row per programme x task x label.

| Column | Definition |
|---|---|
| `programme`, `task`, `label` | The label's identity. |
| `n_items` | Items with this label. |
| `n_annotators` | Distinct annotators on this programme x task. |
| `n_true` | Items whose majority-consolidated value for this label is true. |
| `pct_agree` | Raw percentage agreement on the calibration overlap. |
| `alpha` | Krippendorff's alpha on the calibration overlap. |
| `alpha_ci_low`, `alpha_ci_high` | Bootstrap confidence interval for `alpha`. |
| `n_items_calibration` | Items alpha was actually computed on - the calibration overlap, typically ~30, **not** `n_items`. |
| `degenerate_calibration` | True where the label never varies in the pairable overlap; False where it does vary. **Blank where there is no pairable overlap at all** - too few annotators saw the same records, so nothing was measured, which is what the blank `alpha` beside it says too. |

**Caveats.**

- `n_items` / `n_true` are the *pooled production+calibration* prevalence over items; `alpha`, `pct_agree` and `n_items_calibration` describe the *calibration overlap only*.
- `alpha`, `pct_agree`, `n_items_calibration` and the interval are **recomputed from the frozen export CSVs** as the report is built, with pragmata's own IAA implementation - not read out of the export's `iaa/report.json`. That file records no seed, and a re-export overwrites the CSVs beside it without regenerating it, so its interval could neither be re-derived nor be trusted to describe the rows in this table.
- `alpha` itself is **analytic** (`1 - Do/De` off the coincidence matrix); only `alpha_ci_low` / `alpha_ci_high` are bootstrapped, at 1000 resamples with seed 0 at the 0.95 level (all three recorded in the `*-provenance.json`). So the point estimate moves only when the underlying calibration data does, while the bounds also move if those parameters change - and, being seeded, they re-derive exactly from the same tree.
- Consolidation is pragmata's own `consolidate_labels_by_majority` - the function eval scoring ingests through - so these counts are eval's by construction. A label with a strict majority (> half positive) is decided independently; a tied label (a 1-of-2 split) takes its value from the row that matches every strict-majority label, and only from the group's first row in file order when no row does. Either way a tie is settled by row selection rather than by the data.

**Why `alpha = 1.0` is not always evidence of reliability** is in [Report deliverables](report-deliverables.md#agreement-annotation_label_summarycsv).

## `eval_metric_estimates.csv`

- **Purpose:** the curated-corpus metric taxonomy, scored on human labels. 
- **Grain:** one row per task x metric, pooled across programmes - the taxonomy has no per-programme grain.

| Column | Definition |
|---|---|
| `task`, `metric` | The estimate's identity. |
| `point` | The point estimate. |
| `ci_low`, `ci_high` | Confidence interval, at `ci_level`. |
| `method` | Interval method (Wilson for rates, bootstrap for the continuous retrieval metrics). |
| `n` | Items the metric averages over, after the filtering `policy` names. Read beside `n_panels_skipped`. |
| `n_examples` | Queries scored, as pragmata counted them. |
| `ci_level` | Confidence level, 0.95. |
| `top_k` | `max(chunk_rank)` over the scored panels. |
| `n_panels_skipped` | Incomplete retrieval panels pragmata dropped before scoring. |
| `policy` | The filter combination: `calib-complete` is the reportable one. |
| `source_labels` | Label(s) the metric is computed from. |
| `alpha_min` | Weakest pooled alpha among those labels - the conservative read. |
| `alpha_min_label` | Which label that was. |
| `alpha_n_items` | Calibration items behind `alpha_min`. |
| `alpha_min_degenerate` | True where `alpha_min` is the undefined-returns-1.0 case. |
| `status` | `ok`, `undefined_no_denominator` (a conditional rate with an empty denominator), or `no_rows_after_filter`. |

**Caveats.**

- The `alpha_*` columns are the pooled alpha over every programme's calibration items.
- `top_k` varies per query. It is `max(chunk_rank)`, not a configured K.

**What the intervals do and do not cover**, and what `n` has to be read beside, is in [Report deliverables](report-deliverables.md#metric-estimates-eval_metric_estimatescsv).

## `retrieval_manifest.csv`

- **Purpose:** what the retriever returned per query - the join key for the fairness audit.
- **Grain:** one row per (query, retrieved chunk). A query whose retrieval returned nothing keeps one row with an empty `chunk_id` and `n_retrieved_chunks = 0`, so per-query denominators stay right.

| Column | Definition |
|---|---|
| `query_id` | Stable query identifier, e.g. `europas-zukunft_q17`. |
| `programme` | Programme slug (reflecting BSt's domains). |
| `doc_id` | Source document of this chunk. Joins to `corpus_catalog.csv`. |
| `chunk_id` | The retrieved chunk - **synthesised as `<doc_id>-c1`**. The bot returns one passage per document and the pipeline never splits it, so this is 1:1 with `doc_id` by construction, not by data. |
| `rank` | Retrieval rank within this query, 1-based. |
| `score` | The retriever's own relevance value for this chunk, as the bot reported it. Blank where the run that produced the data did not capture it - the bot response is not retained, so it cannot be filled in afterwards. |
| `n_retrieved_chunks` | Chunks this query retrieved (query grain, repeated across its rows). |
| `panel_started` | Query grain repeated across its rows, **retrieval only**: at least one chunk of this query's retrieval panel received a submitted response. *Started*, not complete - contrast `n_panels_complete` in `annotation_operations.csv`. |
| `n_chunks_annotated` | Query grain, repeated across its rows: how many of the query's chunks got a submitted response. |
| `language`, `role`, `topic`, `intent`, `difficulty`, `format`, `spec_stem`, `retried` | Per-query metadata from the querygen spec, carried through unchanged. |
| `query_task` | The querygen spec's own `task` - a description of what the query asks for (e.g. "extract evidence refuting a claim"). |

**Caveats.**

- The source is the curated corpus, a superset of what was annotated - 464 of 1143 queries have at least one annotated chunk in their retrieval panel (`panel_started`).
- `panel_started` and `n_chunks_annotated` are the only columns here derived from annotation state; every other column comes from the curated corpus. They exist because the join that would reproduce them is not available from this bundle: the exports carry no `query_id`, only `record_uuid`, and this file carries no query text. (TODO-DEFERRED - fix this in pragmata)

**How to join this file**, and the row fan-out that makes a naive join wrong, is in [Report deliverables](report-deliverables.md#the-retrieval-manifest).

## `corpus_catalog.csv`

- **Purpose:** one row per document in the publikationsbot corpus - the fairness audit's base population. 
- **Grain:** one row per `doc_id`.

| Column | Definition |
|---|---|
| `doc_id` | Document identifier. Joins to `retrieval_manifest.csv`. |
| `title` | Document title (`hst`), with the catalogue's `¬…¬` non-filing markers around a leading article removed. Present for every document. |
| `subtitle` | Title continuation (`hst_zu`); blank for 844 of 2946 documents. |
| `doi` | DOI where the catalogue records one - 897 of 2946 documents. |
| `catalog_url` | BSt-internal library permalink. Reachable inside the BSt network only. |
| `pub_year` | Four-digit year parsed from the free-text year field; blank if unparseable. |
| `publisher`, `place` | Library metadata, verbatim. |
| `extent` | The raw extent string, kept so the page parse is auditable. |
| `extent_pages` | Largest number found in `extent`; blank when it holds no page count. |
| `n_chunks` | Chunks this document contributes to the vector store. |
| `n_authors` | Authors *recorded* on the document (at most three), including any whose name fails the `"Last, First"` parse and so leaves its slot's `_raw` blank. |
| `is_institutional` | The document has recorded authors but no personal names. |
| `author1_gender_raw`, `author2_gender_raw`, `author3_gender_raw` | `gender-guesser`'s six-way verdict for the author in that slot: `female` / `mostly_female` / `andy` / `unknown` / `mostly_male` / `male`. Blank where the slot holds no name **and** where it holds one that does not parse - the `_collapsed` column beside it separates those two. |
| `author1_gender_collapsed`, `author2_gender_collapsed`, `author3_gender_collapsed` | That slot's verdict under our rule (below): `female` / `male` / `unknown` / `institutional`, or blank where the slot holds no author. |
| `author_gender_collapsed` | Majority across the document's authors under the same rule; `mixed` on a tie; `institutional` where names are recorded but none parse; `unknown` where no author is recorded at all, or where every parsed name came back `andy` or `unknown`. |

**One pair per author slot**, aligned to the metadata's `verf1..verf3` (`pers1` stands in for `verf1` where no `verf*` field exists). `author2_*` is always the `verf2` slot - slots are never compacted, so a document recording `verf1` and `verf3` with no `verf2` leaves `author2_*` blank and its second author in `author3_*`. Gender comes in pairs by design: `_raw` is what `gender-guesser` returned, `_collapsed` is the decision we made about it.

**The collapse rule**, applied identically in every `_collapsed` column:

| Slot state | `_raw` | `_collapsed` |
|---|---|---|
| `female` or `mostly_female` | the verdict | `female` |
| `male` or `mostly_male` | the verdict | `male` |
| `andy` (ambiguous) or `unknown` (not in the dictionary) | the verdict | `unknown` - an author, unclassified, excluded from any majority |
| a name is recorded but does not parse as `"Last, First"` | blank | `institutional` |
| no name in this slot | blank | blank |

**Caveats.**

- The corpus is a live database with no version of its own, so the `*-provenance.json` pins it by row count plus a checksum over the per-document chunk counts rather than by file hash. Either changing means the corpus moved under the catalog.
- **What the store holds but this catalog does not.** Of its 22 metadata keys, 13 are rolled up here. Left out deliberately: `url_doi` (it is `https://doi.org/` + `doi`), `mediengrp` (the constant `"G"` on all 544,692 chunks), `mediennr` (a second document id), `filename`/`filepath_internal`/`source` (internal paths), and the per-chunk `headline` - a section heading has no document-grain meaning, and `retrieval_manifest.csv` cannot join to it either, because its `chunk_id` is the pipeline's own `<doc_id>-c1` rather than a key this store holds.

**What the inferred gender columns can and cannot support**, and how to count across the author slots without misreading them, is in [Report deliverables](report-deliverables.md#the-corpus-catalog-and-the-fairness-audit).

## `synthetic_metric_estimates.csv`

Written as `synthetic_metric_estimates.<population>.csv`, one file per predicted population.

- **Purpose:** the same curated-corpus metric taxonomy as `eval_metric_estimates.csv`, scored on a *synthetic evaluator's* predictions instead of on human labels. Produced by the same `pragmata eval score` CLI, from the same eval pin, with `--prediction-id` in place of `--path`.
- **Grain:** one row per task x metric, over one predicted population.

Every column means exactly what it means in [`eval_metric_estimates.csv`](#eval_metric_estimatescsv) - the row builder is literally shared - with two differences and three additions:

| Column | Definition |
|---|---|
| *(the `alpha_*` four)* | **Absent by definition.** A prediction has one label per item, so there is no annotator disagreement to measure and no calibration population to measure it on. What replaces them is not in this file: it is the evaluator's own quality, in `evaluator_metrics.csv`. |
| `policy` | The same two-part slug shape, with `pred-` as the first part: `pred-complete` (the reportable one) or `pred-allpanels`. `calib-`/`prod-` cannot apply - predictions carry no annotator, so nothing was double-annotated. |
| `source_labels` | Unchanged in meaning: which label(s) the *metric's formula* reads. It is what says whether a metric rests on a label this evaluator was trained for at all. |
| `evaluator_run_id` | The training run whose model produced the predictions. Joins to `evaluator_metrics.csv`'s `training`, and to that run's `train_provenance.workspace.json`. |
| `prediction_id` | The prediction directory these numbers were scored from, `<evaluator_run_id>-<population>`. What `eval score --prediction-id` was given. |
| `population` | Which unlabelled rows were predicted: `annotated` (the frozen export with labels stripped - the rows the human metrics describe) or `corpus` (the curated corpus, most of which was never annotated). |
| `status` | As in the human CSV, plus **`evaluator_labels_incomplete`**: the evaluator does not predict a label pragmata's score contract requires, so the metric was not computed. This is grounding, always - see below. |

**How to read these numbers** - the in-sample `annotated` population, the evaluator-quality caveat on `corpus`, the always-zero grounding rows, and why retrieval's `n` is not comparable across populations - is in [Synthetic evaluators](synthetic-evaluators.md#the-synthetic-estimates).

## `evaluator_metrics.csv`

- **Purpose:** how good each synthetic evaluator is, per label. The file to read beside any `synthetic_metric_estimates.*.csv` number.
- **Grain:** one row per task x label x training run, on **that run's own held-out test split**.

| Column | Definition |
|---|---|
| `task` | `retrieval`, `grounding` or `generation`. |
| `label` | One of the task's label columns - but only the ones this run actually trained. |
| `training` | The evaluator training run id (e.g. `a1b33eec8c9c41f181c61cbd8400913a`). The join key to that run's own records - `train_provenance.workspace.json` beside its checkpoints, and the prediction directories named after it. |
| `roc_auc` | Area under the ROC curve for this label, as `tlmtc` reported it. Threshold-independent, where `f1`/`precision`/`recall` all depend on the run's decision threshold. |
| `accuracy` | Fraction of test rows classified correctly. **Derived, not persisted** - see below. Blank on degenerate labels. |
| `f1`, `precision`, `recall` | At the run's own persisted decision threshold, as `tlmtc` reported them. |
| `n` | Rows in the run's held-out test split (`data/test.parquet`) - 409 retrieval, 112 grounding, 183 generation. The same value on every row of a task, because every label is scored on the same split. |

**How `accuracy` is derived.** `tlmtc` persists `f1`, `precision`, `recall`, `roc_auc`, `pr_auc`, `true_prevalence` and `pred_prevalence` per label, and *not* accuracy. Three of those (`true_prevalence`, `recall`, `pred_prevalence`), with the split size `n`, pin the whole 2x2 table, so the reconstruction is exact rather than approximate:

```
P  = true_prevalence * n      TP = recall * P       PP = pred_prevalence * n
FP = PP - TP                  FN = P - TP           TN = n - TP - FP - FN
accuracy = (TP + TN) / n
```

Every one of those is a count of test rows and must come out whole; each is checked to within 0.01 rows and the run **aborts** on a miss, because publishing a plausible accuracy derived from the wrong model of these metrics is worse than failing. The derivation and the tolerance are also written into the `*.provenance.json`, since a derived column that appears in no input is the one thing a reader of the CSV cannot check.

**When a value is blank or a row is absent.**

- **`accuracy` is blank where `pred_prevalence = 0`** - the evaluator never predicts the label positive. It is still determined there (`TP = FP = 0`, so it equals `1 - true_prevalence`) and is left blank deliberately: filled in, it reads as performance when what it measures is the prevalence of the negative class. The `f1`/`precision`/`recall` zeros beside it say what happened. Currently `grounding/contradicted_claim_present`, `grounding/fabricated_source` and `generation/unsafe_content`.
- **Grounding contributes three labels, not five.** `support_present` and `source_cited` have too few negative items for any split ratio to give `tlmtc` full class support, so they are not trained and have no row here. Their absence is recorded in the `*.provenance.json` as `labels_not_trained` rather than written as blank rows, because a blank row in a metrics table reads as a measurement of zero.

**How to read these numbers** - why `accuracy` is a weak summary on skewed labels, why `n` this small is directional at best, and what the file does and does not describe - is in [Synthetic evaluators](synthetic-evaluators.md#the-evaluator-metrics).

## `evaluator_calibration.csv`

- **Purpose:** whether an evaluator's stated probabilities mean what they say - the reliability data behind a calibration curve.
- **Grain:** one row per task x label x probability bin, on **that run's own held-out test split**. Bins with no rows in them are omitted, so a task x label has at most 10 rows and usually fewer.

| Column | Definition |
|---|---|
| `task` | `retrieval`, `grounding` or `generation`. |
| `label` | One of the run's trained labels (grounding: three of five, as above). |
| `prob_bin` | One of ten fixed-width bins over the predicted probability: `[0.0,0.1)`, `[0.1,0.2)`, ... `[0.9,1.0]`. The top bin is closed so a probability of exactly 1.0 has somewhere to go. |
| `mean_pred` | Mean predicted probability of the rows in this bin. Plot against `frac_true`; a perfectly calibrated model puts every point on the diagonal. |
| `frac_true` | Fraction of rows in this bin whose held-out label is actually positive. |
| `n` | Rows in this bin. **Load-bearing - see the caveat.** |

**When a row is absent.** Empty bins are skipped rather than written as zeros: a row of zeros would read as "the model was right 0% of the time here", where an absent row is the absence of evidence it actually is. A label whose predictions never leave the bottom bin therefore has exactly one row - currently `grounding/contradicted_claim_present`, `grounding/fabricated_source` and `generation/unsafe_content`, each a single `[0.0,0.1)` row covering the whole split.

**Where the probabilities come from.** `tlmtc` persists aggregate and per-label metrics, not the per-row scores behind them, so each run is re-applied to its own test split through the ordinary prediction path - see [Synthetic evaluators](synthetic-evaluators.md#the-calibration-curve). Inference is deterministic given the same model artifacts and batching, so a re-run reproduces these bins; `mean_pred` may move in the last decimal under a different `BATCH_SIZE` (floating-point accumulation), which does not move any bin membership.

**How to read these numbers** - why `n` is the first column to look at, and what calibration does and does not tell you about the decision threshold - is in [Synthetic evaluators](synthetic-evaluators.md#the-calibration-curve).

## `dsl_metric_estimates.csv`

- **Purpose:** the same curated-corpus metric taxonomy as `eval_metric_estimates.csv`, estimated three ways over the `corpus` population, or the part of it with enough human labels to correct: from the human labels alone, from a surrogate's automated labels alone, and from both together by design-based supervised learning (DSL; Egami, Hinck, Stewart and Wei, NeurIPS 2023). A surrogate is whatever wrote the prediction directory - a fine-tuned evaluator or an LLM judge.
- **Grain:** one row per prediction x task x metric x subgroup level. The whole-population row has `subgroup` = `level` = `all`.

The unit is the **record** (`record_uuid`) for every metric: one query-response pair for grounding and generation, one query with its panel of retrieved chunks for retrieval. A pair curated into two programmes is one record, counted once, under the programme its prediction names (`source_domain`) - its **stratum**. `pi`, the probability that a record was labelled, is taken to be the labelled share of its stratum, computed after exclusions and recorded per stratum in the `*.provenance.json`. That is an **assumption** - that labelling was random within programme x task - and not a design: nobody set these probabilities.

A record is **labelled** where the export of its own programme supplies a human value for it: for grounding and generation, where it has an item there; for retrieval, where the panel annotated there is the predicted panel, chunk for chunk. Anything less is an unlabelled unit. Two rules follow, each with its count per prediction in the `*.provenance.json`:

- **Responses in another programme's export are not used** (`n_annotated_in_other_programme` records; `n_annotated_only_in_other_programme` of them have no response at home and are unlabelled). "Labelled" has to mean labelled by the process that was random within the stratum, and two programmes' partial panels must not add up to a complete one. `eval_metric_estimates.csv` pools every export, so its labelled counts can be higher.
- **A retrieval panel is checked against the prediction, not against the export's own `n_retrieved_chunks`** (`n_panels_not_matching_prediction`). That column is -1 on records exported before the metadata backfill, where a partly annotated panel cannot be told from a complete one.

**Only well-labelled programmes are corrected.** A programme with fewer than `min_labelled` labelled records for the task is outside the **corrected population**. Every row is computed on the corrected population alone - `human_only`, `automated_only` and `dsl` on the same records - so a row with `n_uncorrected` above 0 describes the programmes that remain, not the corpus. A programme left out keeps its row, with `automated_only` and nothing else.

| Column | Definition |
|---|---|
| `task`, `metric` | The estimate's identity - the rows of `eval_metric_estimates.csv`. |
| `subgroup`, `level` | Which part of the population the row describes: `all`/`all`, or one level of `programme`, `intent` or `language`. A record whose metadata is missing has the level `unknown`. |
| `n_population` | Records the row's three estimates are computed on: those of that part of the population, after exclusions, that sit in the corrected population. Where there are none, all of that part - the row is then `automated_only` alone. |
| `n_labelled` | Of those, the records with a human value. |
| `n_uncorrected` | The rest of that part: records in a programme below `min_labelled` for this task. They are in none of the row's estimates - all three describe the same records - and `n_population` + `n_uncorrected` is that part's size in the corpus, except on a row lying wholly in such programmes, where both are. |
| `human_only` | The human labels alone: the labelled records' mean, each weighted by 1 / `pi` - over a whole population, each programme's labelled mean weighted by the programme's share of the population. The paper's gold-standard-only comparator. |
| `automated_only` | The mean of the automated value `q` over every record of the row: the metric as the surrogate's own labels give it. The paper's surrogate-only comparator. |
| `dsl` | The corrected estimate: the mean over every record of the row of the pseudo-outcome `g + (r / pi) * (y - g)`. `y` is the human value, `r` is 1 where the record is labelled, and `g` is a prediction of the human value from the surrogate's output and the programme, made for each record by a model fitted on the labelled records of the **other** folds. For the conditional rate, the ratio of two such means (numerator: cited and fabricated; denominator: cited). |
| `*_se`, `*_ci_low`, `*_ci_high` | For each of the three: standard error, and the normal interval at `ci_level` - the estimate plus or minus 1.96 standard errors at 0.95. `dsl_se` is the paper's: the root of the summed squared deviations of the pseudo-outcome from `dsl`, over the number of records. `automated_only_se` is the same for `q`. `human_only_se` counts each programme's labelled scatter at the size of its labelled sample and its level at the size of the programme. There is no bootstrap. Blank where every value behind the estimate is the same (thirty labelled values that are all 1: no variation seen is not no uncertainty), and - for `human_only` and `dsl` - on a row with fewer than two labelled records. |
| `dsl_pi_panel_size`, `dsl_pi_panel_size_se` | Retrieval only, blank elsewhere. `dsl` and `dsl_se` again, with `pi` taken per programme x panel-size half instead of per programme: a second assumption about which panels got finished, beside the first so that the distance between them can be read. A programme is split at its median panel size where both halves then hold at least 10 labelled records, and keeps its one `pi` otherwise - so no cell is empty. The cells and their counts are in the `*.provenance.json`. |
| `ess_gain` | Variance of `human_only` over that of `dsl`, the squared ratio of the two standard errors: how many times more labelled records the human labels would need, on their own, to be as precise as `dsl`. Blank unless both standard errors are present. |
| `ci_level` | Confidence level, 0.95. |
| `min_labelled` | The cutoff the file was written under: labelled records a programme needs, for the task, to be corrected. 30 by default; 1 means every programme with a label was. |
| `source_labels` | Label(s) the metric is computed from, as in `eval_metric_estimates.csv`. |
| `evaluator_run_id`, `prediction_id`, `population` | The surrogate, as in `synthetic_metric_estimates.csv`. `prediction_id` is the key: `evaluator_run_id` is blank where the prediction's own record names none. `population` is always `corpus`. |
| `status` | `ok`; `partly_uncorrected` (`n_uncorrected` > 0: the row describes the rest); `uncorrected_no_labels` (`n_labelled` = 0, nothing to correct with: `automated_only` alone, `human_only` and `dsl` blank); `below_min_labelled` (the row has labelled records but lies wholly in programmes below the cutoff: `automated_only` alone, the other two withheld); `evaluator_labels_incomplete` (the surrogate predicts no label the metric reads: one row, no estimates); `undefined_no_denominator` (a conditional rate whose corrected denominator is not positive). |

**Caveats.**

- **The labelling mechanism is assumed.** The method's guarantee is for labelling probabilities the researcher set. Here they are read off the data under the assumption that labelling was random within programme x task; [`dsl_balance.csv`](#dsl_balancecsv) can contradict that and cannot confirm it. For retrieval, compare `dsl` with `dsl_pi_panel_size`: a gap well beyond `dsl_se` says the estimate depends on which of the two assumptions is made.
- **What `g` is fitted from.** The record's automated value of the metric; for a fine-tuned evaluator's grounding and generation predictions, also its predicted probabilities of the labels the metric reads; and the programme. The model is an L2-penalised logistic regression where the human value is 0 or 1 and a ridge regression, clipped to the labelled range, otherwise - where the paper's experiments use generalised random forests. Its consistency does not depend on the model; its precision does. Folds, predictors and penalties are in the `*.provenance.json`.
- **An `all` row is the corpus only where `n_uncorrected` is 0.** Otherwise it is the corrected programmes, and no row of this file is a corrected estimate for the whole corpus. The programmes left out are the `programme` rows with status `below_min_labelled` or `uncorrected_no_labels`, and are listed with their counts in the `*.provenance.json`.
- **`below_min_labelled` withholds, `uncorrected_no_labels` has nothing to withhold.** Both rows are automated-only. The first has human labels, too few to correct with; the second has none - a programme never annotated for the task, or an intent no labelled record has.
- **The estimates are about records like these, not about this list of them.** The target is the metric in the population the curated corpus was drawn from, of which the corpus is one draw. The intervals therefore count the luck of which records are in the corpus as well as the luck of which were labelled. For the corpus as a fixed list they are conservative - too wide, the more so the larger the labelled share: by about 40% with four records in ten labelled, and by 80% with six in ten.
- **Excluded ids are a fixed removal, not a random one.** `--exclude` takes hand-picked records out of the population and out of the labelled sample alike. The estimates then describe the corpus without them, and nothing makes that the same number as for the corpus with them.
- **`human_only` is not `point` in `eval_metric_estimates.csv`.** That file pools every labelled item with equal weight, so a heavily annotated programme counts for more. Here each programme counts by its share of the corpus. The two also differ in population - this file leaves out the excluded ids, any labelled record the prediction does not cover and any response made outside the record's own programme - and in interval method, normal here against Wilson there.
- **Estimates and intervals are not clipped to [0, 1].** The correction is an average of terms that can be negative or exceed 1, and a clipped interval would no longer be the one the method gives.
- **A subgroup's row is the mean of its own records' pseudo-outcomes**, with the `pi` and the `g` of the whole table - neither is recomputed inside the subgroup.
- Per-record values on both sides come from pragmata's own metric functions at the eval pin; a record's responses are majority-consolidated exactly as for `eval_metric_estimates.csv`.

**What the estimate assumes, and when its interval can be trusted**, is in [Synthetic evaluators](synthetic-evaluators.md#the-dsl-correction).

## `dsl_balance.csv`

- **Purpose:** a check on the assumption `dsl_metric_estimates.csv` rests on - that which records were labelled is random within a programme. Labelled and unlabelled records are compared on quantities fixed before labelling, and each difference is set against what random labelling would produce by chance. It can show that labelling leaned on one of the listed variables; it cannot show that labelling was random.
- **Grain:** one row per prediction x task x programme x variable, and one pooled row per prediction x task x variable.

| Column | Definition |
|---|---|
| `task`, `programme` | The stratum. `programme` = `all` marks the pooled row: the programmes' differences combined with weights `n_labelled` x `n_unlabelled` / N, and standardised by the within-programme spread. |
| `variable` | What is compared. An automated value is named by its metric (`<metric>[numerator]` and `<metric>[denominator]` for the conditional rate). The covariates are `n_retrieved_chunks` and one indicator per level of `intent` and `language`, written `intent=<level>`. |
| `variable_kind` | `automated_value` or `covariate`. |
| `n_labelled`, `n_unlabelled` | Records on each side with a value for the variable. |
| `mean_labelled`, `mean_unlabelled` | The variable's mean on each side. For an indicator, the share at that level. On the pooled row, the programmes' means under the pooling weights. |
| `smd` | Standardised mean difference: the gap between the two means over the square root of the average of the two variances. |
| `smd_se` | The standard error `smd` would have if labelling were random: the gap then has variance S^2 (1 / `n_labelled` + 1 / `n_unlabelled`), S^2 being the variable's variance over the programme. |
| `p_value` | Two-sided, by normal approximation, for the gap against that variance. Rough below about ten labelled records. |
| `evaluator_run_id`, `prediction_id`, `population` | As in `dsl_metric_estimates.csv`. Covariate rows repeat across the predictions of a task. |
| `status` | `ok`; `too_few_units` (fewer than two records on a side); `zero_variance` (neither side varies but the means differ, so no `smd`). |

**Caveats.**

- **`smd` means nothing without `smd_se`.** The usual reading - worry above 0.1 - assumes large groups. With labelling perfectly random, |`smd`| exceeds 0.1 in about half the rows at 70 labelled records and in more than four in five at 5 or fewer. Read `smd` against `smd_se`, or read `p_value`; and with dozens of rows per task, expect one in twenty under 0.05 by chance.
- **The pooled row is the one with power.** A lean too small to see in any one programme can show there. A programme with a handful of labelled records can show nothing either way.
- **The `automated_value` rows restate the estimates.** Within a programme, `dsl` - `human_only` equals (1 - `pi`) x the unlabelled-minus-labelled gap in the prediction `g`, which is a function of the automated value. A large `smd` there is the correction at work, or labelling that leaned - the row cannot tell which, so the covariate rows are the ones that test the assumption.
- **No row tests what was not measured.** Labelling can depend on something absent from the file.

## Appendix - what breaks if you edit this file (read first)
>3 points in the pipeline depend on this md by path and by hash:
>
> - **Injected into every deliverable.** `scripts/lib/workspace.py` (`DATA_DICTIONARY`) writes
>   this file's `{path, sha256}` into every `*.provenance.json`, and `write_csv()` copies the
>   file itself into the output directory beside the CSVs whose `.provenance.json` carries that pin. The
>   eval scripts refuse to run if it is missing.
> - **Pinned by the committed record.** `reproducibility/<date>-eval-report/pins.sha256`
>   pins the copy that travelled with that date's CSVs, at the hash this file had then -
>   binding the delivered numbers to that exact wording. (The pin resolves under `reports/`,
>   which is not in git, so it reads `ABSENT` until the tree is fetched.)
>   **This file was `eval-data-dictionary.md` up to and including the 2026-07-31 report**, so the 07-30 and 07-31 bundles pin that name. That is correct and is not a mismatch: a historical pin names the bytes that shipped, under the name they shipped as. Bundles from here on pin `data-dictionary.md`.
> - **Implemented in code.** `scripts/eval/eval_common.py` is the executable half of the
>   vocabulary defined here (`response`, `record`, `item`, `panel`, `query group`) and is kept
>   in step with it. Referenced from `docs/report-deliverables.md`, `docs/IMPLEMENTATION-GUIDE.md`,
>   `docs/reproducibility.md`, the `Makefile` header, and the annotation report's footnotes.
>
> **Re: editing.** Any byte change moves the SHA-256, and the `*.provenance.json` files already
> shipped to BSt no longer match it; renaming this file breaks the pinned path as well. Change it as part
> of regenerating `reports/eval/<date>/` and re-pinning the bundle, never on its own.
