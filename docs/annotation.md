# Annotation pipeline

Generate synthetic queries, run them through the publikationsbot, and load the results into Argilla for annotation.

```mermaid
flowchart TD
  specs["querygen_specs + _runtime.yaml"] -->|run_querygen.sh| sq[synthetic_queries.csv]
  sq -->|run_bot.py| jsonl[publikationsbot JSONL]
  jsonl -->|build_combined.py| comb["per-domain combined.jsonl"]
  comb -->|"setup.sh + import.sh"| arg[("Argilla: 3 tasks × prod/calibration")]
```

Everything under `data/` is gitignored - see [Data & secrets](configuration.md#data--secrets).

## Orchestrator

`scripts/pipeline.sh` runs any contiguous slice of the stages over an optional domain filter, owning the cross-cutting concerns the stage scripts don't: stage-aware pre-flight, lockfile, bot parallelism, tee logging, continue-on-error.

| Invocation                             | Covers                          |
| -------------------------------------- | ------------------------------- |
| `pipeline.sh`                          | full pipeline                   |
| `pipeline.sh --to bot-run`             | querygen-run + bot-run          |
| `pipeline.sh --from combine-run`       | combine-run + the two annotation stages |
| `pipeline.sh --only annotation-setup`  | provision workspaces/users      |
| `pipeline.sh --only annotation-import` | import every domain             |

`--filter` takes domains (`querygen-run`/`bot-run` expand each to `<domain>` + `<domain>_edgecase`); `--dry-run` prints the plan without running (`make plan`).

`setup.sh` and `import.sh` are thin wrappers over pragmata's native `annotation setup` / `annotation import`. The only workspace-specific bits are the password merge in `setup.sh` (see [Annotator roster](configuration.md#annotator-roster)) and `import.sh`'s inline `jq` projection. For anything non-standard, call the pragmata CLI directly.

## Running it

```bash
make pipeline                                 # full pipeline, all domains
make pipeline TO=bot-run FILTER=gesundheit    # querygen-run + bot-run for one domain
tmux new -s pipeline 'make pipeline'          # unattended, survives disconnect
```

## Logging & reporting

- **Logging** is automatic: the nightly job - `scripts/daily.sh` (`make annotation-snapshot`) - chains `export.sh` (submitted annotations → per-domain CSVs) then `log.py --use-export` (live counts + inter-annotator agreement + cadence → append one snapshot to `logs/annotation/log.jsonl`). `export.sh` and `make annotation-freeze` share a lock (`.export.lock`), so a freeze can never copy a tree the cron is halfway through rewriting; whichever runs second exits 3.
- **Reporting** is manual (`make annotation-report`): render the latest snapshot into `reports/annotation/<date>/` - `report_tables.py` writes `report.md` (pure data tables), `plot_summary.py` writes the PNGs, and `_latest` is repointed to the newest.

Each snapshot carries three metrics (production vs calibration where it applies):

1. **Counts** - submitted responses (the work count), completed records (met `min_submitted`), and total records.
2. **Calibration agreement** - Krippendorff α over the calibration overlap. The headline is **pooled**: item-level data from every domain goes into one reliability matrix per (task, label), and those α are averaged unweighted across labels to give a figure per task. α is a ratio (1 − Do/De), and ratios do not average: the mean of per-domain α is not the α of the pooled data. Per-domain values stay a diagnostic in the report's collapsed breakdown. Each pooled α is published with the marginals behind it (ratings, minority-class count, prevalence, De), because a label whose minority class is small has De ≈ 0 and an unstable α; a degenerate one is flagged ⚠ in the table, and why that flag matters is in [Report deliverables](report-deliverables.md#agreement-annotation_label_summarycsv).
3. **Cadence** - median seconds between consecutive submissions, per-annotator (individual pace) and global (team throughput). A session guard drops gaps over `LOG_SESSION_GAP_MIN` (default 30 min) as pauses.

Timestamps come from the REST endpoint - the SDK and export CSVs drop per-response submission times. `log.py` emits a one-line status, not tables; pass `--summary` for an ad-hoc table. Nightly cron:

```cron
0 2 * * * /home/azureuser/pragmata-workspace/scripts/daily.sh > /dev/null 2>&1
```

## Annotator guidelines

Two documents are the complete written guidance annotators received. `docs/annotation-guidelines/` holds a redacted PDF and a Markdown transcription of each; the originals are not published in this repository because they contain personal data, and are pinned below by sha256.

- **Intro handout** (15.05.2026): [`intro-2026-05-15.redacted.pdf`](annotation-guidelines/intro-2026-05-15.redacted.pdf) (sha256 `c1f752d0715a3da7f6044de23a9f0d2d5351f8c2eca10eb5b1557692a1408f72`), transcribed in [`intro-2026-05-15.md`](annotation-guidelines/intro-2026-05-15.md). Original: `Annotationsprozess - Einführende Erläuterung.pdf`, sha256 `c19c55408bd0c0d2b0f6029835f83eaf8b64bb8d0917e1a186d55dbd36e79326`.
- **FAQ** (09.06.2026, the date in its page header): [`faq-2026-06-09.redacted.pdf`](annotation-guidelines/faq-2026-06-09.redacted.pdf) (sha256 `e0cad4964cb76c7b7027574c5da6720c0100681da25732a5ef20ce19c2390f11`), transcribed in [`faq-2026-06-09.md`](annotation-guidelines/faq-2026-06-09.md). Original: a Word file downloaded as `260617_Annotation_FAQ_de.docx`, sha256 `a9c4f3360670c4f7258d2793909cbd465c52d0944c5158caed08b180df94d436` - the `260617` is only its download name, the document's own date is 09.06.2026. The redacted PDF is a Word export of a cleaned copy.
- Redacted in both: the author names in the page headers (the date stays) and all document metadata. Redacted in the FAQ only: the avatar initials of the logged-in user in the grounding screenshot (pixels removed), and the Word file's records of who edited and commented - a display name, an email address and a directory user id. No guidance text and no other screenshot content was changed.
- The `.md` files are verbatim transcriptions - typos, numbering and punctuation included - with `[Abbildung: ...]` image placeholders as the only additions. They match the redacted versions: the removed header names are their only departure from the originals' text. They are used as prompt text and reproduced in publications, so never edit them for style.
- The FAQ is dated about three and a half weeks after the handout (25 days), so labels made before then were made without it. It covers retrieval and grounding only - there is no generation section.
- The original FAQ carries one margin comment, "Gilt auch für Retrieval!", on its last question (no outside research). A comment is not body text, so the transcription omits it, and the redacted PDF is exported without it.
- The in-tool Argilla guideline text was a placeholder: in pragmata at the annotation pin (`94e821965eaa7f3cc7a4951d35e1603604dd48f0`), `src/pragmata/core/annotation/locales/de.yaml` sets `guidelines:` to "Retrieval. TODO: Nach erster Annotationsiteration überarbeiten." (likewise Grounding, Generation).
- The question wording in the UI is the `questions:` block of that same file - all eight configs in `configs/annotation/domains/` set `locale: de`. The FAQ's screenshots show exactly that German wording; the handout's screenshots show an earlier English wording that matches neither locale file at the pin.

## Backup & restore

`scripts/annotation/argilla_backup.py` (`make annotation-backup`) takes a status-preserving snapshot of every Argilla dataset - records, metadata, suggestions, and responses with their `submitted`/`draft`/`discarded` status (the SDK's own `to_disk` drops response status). Read-only; writes a timestamped tree under `argilla_backup/<UTC-ts>/` plus a `manifest.json`.

```bash
make annotation-backup                                     # dump all datasets
make annotation-restore DIR=argilla_backup/<ts>            # preview restore (dry-run)
make annotation-restore DIR=argilla_backup/<ts> APPLY=1    # write it
```

`annotation-restore` reinstates the full snapshot - creating any dataset that no longer exists, and writing onto ones that still exist. It always previews first (record counts, plus any response/metadata that would change) and only writes with `APPLY=1`. To narrow the scope with `--workspace` / `--dataset` / `--record-id` (repeatable, AND'd), or restrict attributes with `--only {metadata,suggestions,responses}`, call `scripts/annotation/argilla_backup.py restore` directly. Take a fresh backup before restoring onto a live dataset - restoring rolls the dataset back to the snapshot, discarding anything annotated since.
