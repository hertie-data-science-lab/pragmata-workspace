"""Shared vocabulary for the eval-stage report scripts.

The executable half of ``docs/data-dictionary.md``, which defines response / record /
item / panel / query group and every column of every CSV in prose. The things that decide
a number — which rows count, what an item is, which population a statistic describes — are
defined once here rather than re-derived per script. Keep the two in step.

Import with the same preamble the annotation scripts use::

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
    import eval_common as ec
    import workspace as ws
"""

from __future__ import annotations

import copy
import hashlib
import html
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
import workspace as ws

ws.load_env()  # configs/settings.conf + .env; existing env wins

TASKS = ("retrieval", "grounding", "generation")

# pragmata's own eval tool tree. Named here rather than per script because three stages now
# read it - training writes train_outputs/, prediction writes prediction_outputs/, scoring
# writes scores/ - and the ownership rule in docs/report-deliverables.md is that this tree holds only what
# pragmata put there. Workspace-produced inputs live under data/eval-inputs/.
EVAL_TOOL_ROOT = ws.DATA_DIR / "eval"
TRAIN_OUTPUTS = EVAL_TOOL_ROOT / "train_outputs"
PREDICTION_OUTPUTS = EVAL_TOOL_ROOT / "prediction_outputs"

# The (text, text_pair) column pair per task, mirroring pragmata's TEXT_COLUMNS_BY_TASK
# (core/schemas/eval_input.py). Duplicated for the same reason LABELS is: the staging
# subcommands build CSVs from exports and JSONL and must not need pragmata just to name
# columns. tlmtc sees these renamed to text/text_pair, which is why a prediction CSV read
# back through `eval score --prediction-id` has to be un-renamed again (pragmata's
# _restore_pragmata_text_columns does it).
TEXT_COLUMNS: dict[str, tuple[str, str]] = {
    "retrieval": ("query", "chunk"),
    "grounding": ("answer", "context_set"),
    "generation": ("query", "answer"),
}

# Label columns per task, mirroring pragmata's LABEL_COLUMNS_BY_TASK
# (core/schemas/eval_input.py). Duplicated deliberately: these scripts read exported
# CSVs and must not depend on importing pragmata just to name columns.
LABELS: dict[str, tuple[str, ...]] = {
    "retrieval": ("topically_relevant", "evidence_sufficient", "misleading"),
    "grounding": (
        "support_present",
        "unsupported_claim_present",
        "contradicted_claim_present",
        "source_cited",
        "fabricated_source",
    ),
    "generation": (
        "proper_action",
        "response_on_topic",
        "helpful",
        "incomplete",
        "unsafe_content",
    ),
}

# The labels each task's evaluator is TRAINED on, in the order of LABELS. One table, read by
# staging, training, the fold build's feasibility check and every provenance record, so that
# what is checked and recorded is what is trained. No config field can express it: narrowing
# the label set means reassigning pragmata's LABEL_COLUMNS_BY_TASK, and its settings forbid
# extra keys (train_evaluators._narrow_labels).
#
# The rule is the reporting floor - a label is trained only if it can be reported, which
# takes build_folds.REPORTING_FLOOR items in its smaller class - with two exceptions that are
# forced from outside:
#
# - grounding keeps `contradicted_claim_present`, which is under the floor, because tlmtc
#   refuses a task with fewer than two label columns. It is trained and not reported.
# - generation keeps `unsafe_content`, also under the floor, because pragmata's generation
#   score contract requires all five label columns in a prediction. Without it `eval score`
#   refuses the frame, and every generation metric goes with it, not only the one that
#   rests on the label.
#
# Grounding's other three are not trained. `support_present` and `source_cited` cannot be:
# in the 2026-07-30 export's 447 grounding items - each record's responses consolidated by
# majority, the grain tlmtc splits and trains on - support_present is 445 positive / 2
# negative (672 / 2 at response-row grain) and source_cited is 446 / 1 (669 / 5), and two and
# one negative items cannot give tlmtc class support across a train/val/test split at any
# ratio. `fabricated_source` is under the reporting floor and nothing forces it in. Re-check
# on a future export: `make eval-folds` prints the item counts of every label, and
# `check-sequence-length` those of one task.
#
# The untrained pair is what grounding_presence_rate and citation_presence_rate rest on in
# score_human_annotations.py, and conditional_fabrication_rate needs fabricated_source, so
# the trained evaluator covers strictly less than the human-label metrics do.
TRAINED_LABELS: dict[str, tuple[str, ...]] = {
    "retrieval": LABELS["retrieval"],
    "grounding": ("unsupported_claim_present", "contradicted_claim_present"),
    "generation": LABELS["generation"],
}

# The columns identifying one ITEM — one record's responses majority-consolidated, the
# grain eval ingests. Matches pragmata's _DUPLICATE_KEY_COLUMNS_BY_TASK
# (core/eval/transforms.py). `record_uuid` is the QUERY (for retrieval, its whole panel),
# so a retrieval item is one (record_uuid, chunk_id) pair and a query's panel fans out
# into one row per chunk; a grounding or generation item is one query.
ITEM_KEYS: dict[str, tuple[str, ...]] = {
    "retrieval": ("record_uuid", "chunk_id"),
    "grounding": ("record_uuid",),
    "generation": ("record_uuid",),
}

# --- the canonical freeze: one date and one snapshot behind every report number ------
#
# The pin is data, not code: it lives in configs/eval/freeze.conf so `make annotation-freeze`
# can write it, leaving only the commit to the operator. Read here rather than in each
# script so a refresh moves it once. The snapshot is pinned by timestamp, not taken as
# "the latest": the nightly cron appends one every night, so a report re-run months later
# must still read the line it was built from.
FREEZE_CONF = ws.ROOT / "configs" / "eval" / "freeze.conf"


def _freeze_pin(key: str) -> str:
    """One key from configs/eval/freeze.conf, or exit saying what is missing.

    Loaded into the environment rather than parsed here, reusing the loader that already
    reads settings.conf and .env - which also means an env var of the same name wins, the
    escape hatch a scratch run needs.
    """
    if not FREEZE_CONF.exists():
        raise SystemExit(
            f"missing {FREEZE_CONF.relative_to(ws.ROOT)} - it pins the canonical freeze.\n"
            "  Cut one with `make annotation-freeze`, or restore\n"
            "  the file from git. See docs/report-deliverables.md."
        )
    value = os.environ.get(key, "").strip()
    if not value:
        raise SystemExit(
            f"{key} is unset or empty in {FREEZE_CONF.relative_to(ws.ROOT)}.\n"
            "  Both FREEZE_DATE and CANONICAL_SNAPSHOT_RUN_AT are required."
        )
    return value


ws.load_dotenv(FREEZE_CONF)  # existing env wins, as with settings.conf
FREEZE_DATE = _freeze_pin("FREEZE_DATE")
CANONICAL_SNAPSHOT_RUN_AT = _freeze_pin("CANONICAL_SNAPSHOT_RUN_AT")
FROZEN_EXPORTS = ws.DATA_DIR / "annotation" / "exports-frozen" / FREEZE_DATE

# The bot output that was actually curated into Argilla, so it joins to the annotations.
CURATED_SUFFIX = "_combined.curated.jsonl"

# Excluded from every report output, decided 2026-07-30: the programme was seeded in
# Argilla (70 panels imported) but never staffed, so it has zero annotations in every
# task. It is omitted rather than carried as an n=0 row, because an all-blank row in a
# report table reads as a measurement rather than as an absence. The gap is recorded in
# the reproducibility bundle and in the data dictionary instead.
EXCLUDED_PROGRAMMES = frozenset({"zentrum-fuer-datenmanagement"})


def add_common_args(parser) -> None:
    """Register the arguments every eval report script shares."""
    parser.add_argument(
        "--exports",
        type=Path,
        default=FROZEN_EXPORTS,
        help="Annotation export tree to read (default: the frozen canonical export).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: reports/eval/<today>/).",
    )


def add_snapshot_arg(parser) -> None:
    """Register --snapshot-run-at for the scripts that read a log snapshot."""
    parser.add_argument(
        "--snapshot-run-at",
        default=CANONICAL_SNAPSHOT_RUN_AT,
        help="run_at of the log snapshot to read (default: the canonical one).",
    )


FREEZE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def newest_freeze() -> str | None:
    """The newest dated dir under exports-frozen/, or None if there is none.

    The names are ISO dates, so lexical order is chronological. Anything else there is
    ignored: annotation-freeze refuses such a name, and a stray directory must not be able
    to make a current pin look stale.
    """
    root = FROZEN_EXPORTS.parent
    if not root.is_dir():
        return None
    dated = sorted(
        p.name for p in root.iterdir() if p.is_dir() and FREEZE_DIR_RE.match(p.name)
    )
    return dated[-1] if dated else None


def check_freeze_current() -> None:
    """Refuse to read the canonical freeze while a newer one sits on disk.

    A MISSING freeze already fails loudly (`no such export tree` below). A STALE pin does
    not: cut a new freeze, leave the pin on the old one, and every report silently
    publishes the previous dataset. It stays auditable afterwards - each
    .provenance.json hashes its inputs - but nothing stopped it at the time.

    `make annotation-freeze` writes the pin itself, so this catches what the target
    cannot: a hand-edited freeze.conf, a freeze cut without the target, and - most likely
    - a freeze.conf written but never committed, so another checkout still resolves the
    old date.
    """
    newest = newest_freeze()
    if newest == FREEZE_DATE:
        return
    raise SystemExit(
        f"stale freeze pin: {FREEZE_CONF.relative_to(ws.ROOT)} names {FREEZE_DATE}, but "
        f"{newest} is the newest freeze on disk.\n"
        "  A report built from the older tree would publish the previous dataset. Either\n"
        "  move the pin (`make annotation-freeze` writes it - and commit it), or pass\n"
        "  --exports explicitly to read a non-canonical tree on purpose."
    )


def resolve_exports(exports: Path) -> Path:
    """The export tree to read, allowing for the GPU box holding it somewhere else.

    `transfer-pull` writes only under data/transfer/ - it refuses any destination that would
    escape it - so on the GPU host the canonical freeze arrives at
    data/transfer/exports-frozen/<date>/, not at the data/annotation/exports-frozen/<date>/
    that this module defaults to. Both are the same freeze: the date comes from the committed
    pin either way, so there is no question of picking up different data, only of where it
    physically sits.

    Falls back rather than guessing: an explicit --exports is honoured untouched, and the
    fallback says which tree it settled on, because "which bytes was this built from" is the
    one thing a training or prediction input must not leave implicit.
    """
    if exports.is_dir():
        return exports
    # Only the DEFAULT falls back. An explicitly named tree that is absent is an error: the
    # caller asked for particular bytes, and quietly using different ones instead is worse
    # than failing.
    if exports.resolve() != FROZEN_EXPORTS.resolve():
        raise SystemExit(f"no export tree at {exports}")
    staged = ws.DATA_DIR / "transfer" / "exports-frozen" / FREEZE_DATE
    if staged.is_dir():
        # --exports may be relative, so relative_to alone would raise: same guard as
        # ws.provenance uses on its hashed inputs.
        shown = exports.resolve()
        shown = shown.relative_to(ws.ROOT) if shown.is_relative_to(ws.ROOT) else shown
        print(
            f"note: {shown} is absent; using the pulled tree at "
            f"{staged.relative_to(ws.ROOT)}",
            file=sys.stderr,
        )
        return staged
    raise SystemExit(
        f"no export tree at {exports}.\n"
        f"  Nor a pulled copy at {staged}.\n"
        f"  On the GPU host: make transfer-pull PREFIX=exports-frozen/{FREEZE_DATE}"
    )


def resolve_corpus_dir(explicit: Path | None = None) -> Path:
    """The directory holding the curated per-programme corpus JSONL, wherever this box has it.

    The same two-place rule ``resolve_exports`` applies to the export tree, for the same
    reason: the curated corpus is produced on the CPU box under ``data/publikationsbot/`` and
    reaches the GPU box through the Blob, where ``transfer-pull`` can only land it at
    ``data/transfer/publikationsbot/``. An explicit path is honoured untouched.
    """
    if explicit is not None:
        if not explicit.is_dir():
            raise SystemExit(f"no corpus directory at {explicit}")
        return explicit
    if any(ws.OUT_DIR.glob(f"*{CURATED_SUFFIX}")):
        return ws.OUT_DIR
    staged = ws.DATA_DIR / "transfer" / "publikationsbot"
    if any(staged.glob(f"*{CURATED_SUFFIX}")):
        print(
            f"note: no *{CURATED_SUFFIX} under {ws.OUT_DIR.relative_to(ws.ROOT)}; using the "
            f"pulled copy at {staged.relative_to(ws.ROOT)}",
            file=sys.stderr,
        )
        return staged
    raise SystemExit(
        f"no *{CURATED_SUFFIX} under {ws.OUT_DIR.relative_to(ws.ROOT)}.\n"
        f"  Nor a pulled copy at {staged.relative_to(ws.ROOT)}.\n"
        "  The curated corpus is produced on the CPU box; on the GPU host pull it first:\n"
        "    make transfer-pull PREFIX=publikationsbot"
    )


def programmes(exports: Path) -> list[str]:
    """Programme slugs present in an export tree, sorted, minus the excluded set.

    Read from the tree rather than configs/annotation/domains/ so a programme with an
    export but no config (or vice versa) surfaces as a mismatch instead of being
    silently dropped. EXCLUDED_PROGRAMMES is the one deliberate omission.

    Also where the freeze pin is checked for staleness, because all three report scripts
    pass through here. Gated on the tree actually BEING the canonical freeze rather than
    on --exports having been omitted: the same bytes must behave the same way however the
    path was spelled, so no wrapper can disable the guard by passing the default.
    """
    if not exports.is_dir():
        raise SystemExit(f"no such export tree: {exports}")
    if exports.resolve() == FROZEN_EXPORTS.resolve():
        check_freeze_current()
    return sorted(
        p.name
        for p in exports.iterdir()
        if p.is_dir() and p.name not in EXCLUDED_PROGRAMMES
    )


# Columns every filter and metric below depends on. Asserted once at read time so a
# rename upstream fails loudly here rather than one filter at a time. The dangerous one
# is `n_retrieved_chunks`: it carries the query's true K, and it is what pragmata's
# --skip-incomplete-panels compares the distinct labelled chunk_ids against, so losing it
# would silently score partial retrieval panels — the exact defect this pipeline exists
# to prevent. (`panel_complete` is deliberately NOT here: the export writes the flag, but
# nothing downstream reads it — pragmata derives completeness itself.)
REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "retrieval": (
        "record_uuid",
        "annotator_id",
        "response_status",
        "calibration",
        "chunk_id",
        "chunk_rank",
        "n_retrieved_chunks",
    ),
    "grounding": ("record_uuid", "annotator_id", "response_status", "calibration"),
    "generation": ("record_uuid", "annotator_id", "response_status", "calibration"),
}

# Columns the filters read as booleans or counts, which must also be non-null. A blank
# cell makes pandas type the column `object`, and a bare `.astype(bool)` then maps NaN to
# TRUE, because bool(nan) is truthy - silently, with no error. The consequence inverts
# the filter: a blank `calibration` marks a production query as calibration and drops it
# from the corpus. A blank `n_retrieved_chunks` is the same shape of problem one layer
# down - pragmata cannot compare a panel's labelled chunks against an unknown K, so the
# panel escapes the completeness check. Labels are deliberately NOT here: a discarded
# response legitimately has none.
NON_NULL_COLUMNS: dict[str, tuple[str, ...]] = {
    "retrieval": (
        "response_status",
        "calibration",
        "n_retrieved_chunks",
    ),
    "grounding": ("response_status", "calibration"),
    "generation": ("response_status", "calibration"),
}


def read_task(exports: Path, programme: str, task: str) -> pd.DataFrame:
    """Read one programme's task CSV, asserting the schema the filters rely on.

    Returns an empty frame when the file is absent or empty. That is a real state rather
    than an error: a task can be imported and never annotated, and the callers count it
    as zero instead of failing.
    """
    path = exports / programme / f"{task}.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if frame.empty:
        return pd.DataFrame()
    missing = [
        c for c in REQUIRED_COLUMNS[task] + LABELS[task] if c not in frame.columns
    ]
    if missing:
        raise SystemExit(
            f"{path} is missing column(s) the report filters require: {', '.join(missing)}.\n"
            f"The export schema has changed; fix the scripts rather than letting a filter "
            f"silently pass every row through."
        )
    nulls = {
        c: int(frame[c].isna().sum())
        for c in NON_NULL_COLUMNS[task]
        if frame[c].isna().any()
    }
    if nulls:
        detail = ", ".join(f"{c} ({n} row(s))" for c, n in nulls.items())
        raise SystemExit(
            f"{path} has null values in column(s) the filters read as booleans: {detail}.\n"
            f"A blank would coerce to True and invert the filter - see NON_NULL_COLUMNS."
        )
    return frame


def has_subrows(task: str) -> bool:
    """Whether a task fans one query out into several rows.

    Retrieval does (one row per chunk); grounding and generation are one row per query.
    Derived from ITEM_KEYS so the structural fact lives in one place, rather than
    restating ``task == "retrieval"`` at every site that depends on it - panel
    completeness, chunks-per-query, and the calibration grain all turn on this.
    """
    return len(ITEM_KEYS[task]) > 1


def export_inputs(exports: Path, *, include_iaa: bool = True) -> list[Path]:
    """The export files a report derives from, for provenance hashing.

    One definition so the hashed input set is identical across reports and their
    provenance records stay comparable.
    """
    inputs = sorted(exports.rglob("*.csv"))
    if include_iaa:
        inputs += sorted(exports.rglob("iaa/report.json"))
    return inputs


def export_meta(exports: Path, programme: str) -> dict:
    """A programme's ``annotation_export.meta.json``, or {} if absent."""
    path = exports / programme / "annotation_export.meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def panel_totals(exports: Path, programme: str) -> tuple[int, int]:
    """(n_panels, n_panels_complete) for a programme, from the export's own meta file.

    Taken from ``completeness_summary`` rather than counted off the CSV rows, because
    the rows only cover panels that received at least one submitted response. Counting
    them undercounts the DENOMINATOR — several programmes have panels nobody opened — so
    a row-derived count would hide exactly the coverage gap these columns exist to show.
    """
    summary = export_meta(exports, programme).get("completeness_summary") or {}
    return int(summary.get("n_panels", 0)), int(summary.get("n_complete", 0))


def submitted(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only submitted responses.

    Applied explicitly rather than trusting that today's exports happen to carry no
    discarded rows: exports run with include_discarded=true, a discarded response is
    an abstention with no labels, and a null label would silently poison a mean.
    """
    if frame.empty:
        return frame
    return frame[frame["response_status"] == "submitted"]


def keep_calibration_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep calibration ROWS only — the population every IAA alpha describes."""
    if frame.empty:
        return frame.iloc[0:0]
    return frame[frame["calibration"].astype(bool)]


def drop_calibration_queries(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop queries that are ENTIRELY calibration. The correct filter for scoring.

    ``calibration`` is a per-record flag, and a retrieval record is one *chunk* of a
    query's panel — ``record_uuid`` names the query, ``chunk_id`` the chunk within it —
    so calibration marks which chunks were given extra annotators for overlap. Panels
    are routinely mixed: every programme has 16-30 retrieval panels holding both, e.g. a
    demokratie panel with K=7 where ranks 1-6 are production and rank 7 is
    double-annotated calibration.

    Filtering calibration at ROW grain therefore deletes individual chunks out of
    otherwise-complete panels and silently breaks the @K denominators — a mixed panel
    would score precision over 6 of 7 chunks. Grouping on ``record_uuid`` instead keeps
    every panel whole and only removes queries that are wholly calibration (0-13 per
    programme), which are the genuine calibration items.

    Grounding and generation carry one record per query, so their records are never
    mixed and this reduces to the plain row filter — one rule covers all three tasks.
    """
    if frame.empty:
        return frame
    calibration = frame["calibration"].astype(bool)
    all_calibration = calibration.groupby(frame["record_uuid"]).transform("all")
    return frame[~all_calibration]


_CONSOLIDATE: tuple | None = None


def _pragmata_consolidate() -> tuple:
    """pragmata's majority consolidator and its Task enum, cached.

    Resolved through pragmata_eval() - the ONE shadow-import dance this module has -
    and then imported plainly, because whichever pragmata answered that call is the one
    sys.modules now holds. Cached separately because every eval script imports this
    module for its vocabulary, importing pragmata costs seconds, and only the one
    caller below needs it.

    Shadowing swaps the whole `pragmata` package for the rest of the process. That is
    safe for the one script that gets here: annotation_tables.py binds the annotation
    pin's IAA primitives at module import, before any row is read, and those bound
    objects keep working. A caller that imported pragmata lazily AFTER consolidating
    would silently get the other pin.
    """
    global _CONSOLIDATE
    if _CONSOLIDATE is not None:
        return _CONSOLIDATE
    _eval_api, Task, _src_root = pragmata_eval()
    from pragmata.core.eval.transforms import consolidate_labels_by_majority

    _CONSOLIDATE = (consolidate_labels_by_majority, Task)
    return _CONSOLIDATE


def consolidated_prevalence(
    frame: pd.DataFrame, task: str, label: str
) -> tuple[int, int]:
    """(n_items, n_true) for one label, majority-consolidated per item.

    Consolidation IS pragmata's `consolidate_labels_by_majority` — the same function eval
    train and score ingestion run — rather than a local restatement of it, so these are the
    numbers eval would ingest by construction rather than by resemblance. The count is
    therefore of annotated items, not of responses, and n_true counts items whose
    consolidated label is true.

    Ties are pragmata's semantics because pragmata decides them: a strict majority (> half
    positive) sets a label independently; an exact 50/50 takes the value from the row that
    matches every strict-majority label, falling back to the group's first row only when no
    row does. A reimplementation that took the first row's value unconditionally agrees on
    every tie in the 2026-07-30 freeze and is free to diverge on the next export.

    Named `n_items` in the label table and `n_items_annotated` in the operations table (the
    same count at the same grain); see the data dictionary.
    """
    if frame.empty:
        return 0, 0
    consolidate, Task = _pragmata_consolidate()
    # Int labels are the contract, not a workaround: eval score coerces them through
    # pandera and eval train casts them outright, both before consolidating. The export
    # CSVs spell them True/False, which pandas reads as bool - and writing a resolved 0
    # back into a bool column is a hard TypeError in pandas 3. Cast, and let a null label
    # in a submitted response fail here rather than be silently counted.
    labelled = frame.astype({column: "int64" for column in LABELS[task]})
    # One row per item out, in first-occurrence order.
    consolidated = consolidate(labelled, task=Task(task))
    return len(consolidated), int(consolidated[label].sum())


def pooled_agreement(snapshot: dict) -> dict[tuple[str, str], dict]:
    """(task, label) -> pooled agreement stats from a log snapshot.

    The pooled alpha puts every domain's calibration items into ONE reliability matrix
    per (task, label) - the matching population for metrics that are themselves pooled
    across programmes. Carries alpha, ci_lower/ci_upper, n_items, pct_agreement.
    """
    per_task = (snapshot.get("pooled_agreement") or {}).get("per_task") or {}
    return {
        (task, label): stats
        for task, labels in per_task.items()
        for label, stats in (labels.get("per_label") or {}).items()
    }


# --- cross-fitting folds: one assignment per query, shared by all three tasks ------------
#
# K-fold cross-fitting gives every annotated item a prediction from a model that never saw
# it. The assignment is built once by build_folds.py, committed, and read by retraining, the
# LLM judge and the DSL correction alike, so its format is defined here rather than in the
# script that happens to write it. See docs/synthetic-evaluators.md.

FOLDS_DIR = ws.ROOT / "configs" / "eval" / "folds"
FOLDS_CSV = FOLDS_DIR / "folds.csv"

# One row per annotated RECORD, not per query, although the fold is a property of the query:
# the grounding export carries no query text at all (its text columns are the answer and the
# context set), so a consumer holding a grounding row can only reach its fold through
# `record_uuid`. Every staged CSV of every task carries that column, which makes it the one
# join key that works everywhere. `query_key` is what the folds were grouped on, and
# `programme` what they were stratified on.
# The file holds one row per record and one fold column per repetition (fold_column);
# load_folds hands back ONE repetition, in FOLD_COLUMNS.
FOLD_ID_COLUMNS = ("record_uuid", "query_key", "programme")
FOLD_COLUMNS = (*FOLD_ID_COLUMNS, "fold")


def fold_column(rep: int) -> str:
    """The assignment file's column for repetition ``rep``."""
    return f"fold_rep{rep}"


# Bumped whenever query_words or query_key changes what two texts share a key. An
# assignment records the version it was keyed under and load_folds refuses any other: a
# corpus record's fold is found by keying its query NOW and looking that key up in an
# assignment keyed THEN, and across two versions the same question misses.
QUERY_KEY_VERSION = 2

_TRANSLITERATED = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})


def query_words(query: str) -> str:
    """A query reduced to its words: lower-case letters and digits, one space between.

    What is left of a question once everything a copy of it can differ in is gone. In
    order:

    1. HTML entities are unescaped, repeatedly, so `&amp;` and a doubly escaped
       `&amp;amp;` are both `&`;
    2. Unicode NFKC, then `str.casefold()` - ligatures, full-width forms, case, `ß` -> `ss`;
    3. `ä ö ü` -> `ae oe ue`, the German transliteration, then NFKD so that any other
       accent separates from its letter;
    4. letters and digits are kept. Format characters (zero-width space and joiners, soft
       hyphen, byte-order mark) and combining marks are deleted, so they cannot split a
       word. Everything else - whitespace, punctuation of any kind, quotes, dashes,
       symbols - separates words, and runs of it collapse to one space.

    Used as it is by the near-duplicate audit (audit_query_answers.py), and with the
    spaces removed by query_key.
    """
    text = query
    while (unescaped := html.unescape(text)) != text:
        text = unescaped
    text = unicodedata.normalize("NFKC", text).casefold().translate(_TRANSLITERATED)
    kept = []
    for character in unicodedata.normalize("NFKD", text):
        category = unicodedata.category(character)
        if category[0] in "LN":
            kept.append(character)
        elif category != "Cf" and category[0] != "M":
            kept.append(" ")
    return " ".join("".join(kept).split())


def query_key(query: str) -> str:
    """The public key of a query: sha256 over its letters and digits, as 64 hex characters.

    The exports carry no query id, and query text is 1:1 with one, so the text is the
    identity - but raw text does not belong in a committed id list, and raw text is not
    stable either: the same question comes back from an export, a corpus file or a
    hand-edit with a trailing space, a missing question mark, curly quotes, a soft hyphen
    or an escaped ampersand. So the key is taken over query_words with the spaces removed
    as well: nothing but the letters and digits of the question, in order.

    That is deliberately coarse. A key is a function of the text, so it can only MERGE
    questions, never split one, and merging is the safe direction: two questions sharing a
    fold costs nothing, whereas one question straddling two folds is the leak the folds
    exist to prevent. What it cannot see is a rewording - a typo, a dropped word - and
    for that it is not the check: the audit counts near-duplicates across folds by
    similarity, not by this key.
    """
    return hashlib.sha256(query_words(query).replace(" ", "").encode()).hexdigest()


def is_canonical_exports(exports: Path) -> bool:
    """Whether a resolved export tree is the pinned freeze, at either place a box holds it."""
    pulled = ws.DATA_DIR / "transfer" / "exports-frozen" / FREEZE_DATE
    return exports.resolve() in (FROZEN_EXPORTS.resolve(), pulled.resolve())


def export_sha256(exports: Path) -> str:
    """One hash for the export files a pooled staging reads: what "this export" means.

    Over `<programme>/<task>.csv` for every pooled programme and task, as a sorted
    manifest of path and file sha256 (an absent file is recorded as absent). It is what
    ties a fold assignment, and everything staged by it, to an export by content - the
    freeze date says where a tree should have come from, this says what is in it.
    """
    lines = []
    for programme in programmes(exports):
        for task in TASKS:
            path = exports / programme / f"{task}.csv"
            digest = ws.sha256_file(path) if path.is_file() else "absent"
            lines.append(f"{programme}/{task}.csv\t{digest}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def export_stamp(exports: Path) -> dict:
    """What every file staged from an export tree records about that tree.

    ``freeze_date`` is the pinned date ONLY for the pinned freeze. Any other tree gets
    null and ``canonical_freeze: false``: a tree passed with --exports is a development
    input, and stamping it with the pin would let it through every freshness check as the
    citable dataset. require_fresh_staged_csv refuses such a file unless it is used on
    purpose. ``exports`` and ``export_sha256`` say which tree it was, and what was in it.
    """
    canonical = is_canonical_exports(exports)
    shown = exports.resolve()
    shown = shown.relative_to(ws.ROOT) if shown.is_relative_to(ws.ROOT) else shown
    return {
        "freeze_date": FREEZE_DATE if canonical else None,
        "canonical_freeze": canonical,
        "exports": str(shown),
        "export_sha256": export_sha256(exports),
    }


def pool_submitted(exports: Path) -> dict[str, pd.DataFrame]:
    """Every task's submitted responses pooled across programmes, keyed by task.

    The pooling `train_evaluators.combine` and `predict_evaluators.stage_annotated` apply:
    programmes derived from the tree (which also refuses a stale freeze pin), submitted
    responses only, and `source_domain` written rather than trusted. A task nobody annotated
    is an error rather than an empty frame, for the reason `combine` gives.
    """
    names = programmes(exports)
    pooled: dict[str, pd.DataFrame] = {}
    for task in TASKS:
        frames = []
        for programme in names:
            frame = submitted(read_task(exports, programme, task))
            if not frame.empty:
                frames.append(frame.assign(source_domain=programme))
        if not frames:
            raise SystemExit(
                f"no programme contributed any {task} rows from {exports}.\n"
                "  Check the export tree is populated."
            )
        pooled[task] = pd.concat(frames, ignore_index=True)
    return pooled


def consolidated_items(
    frame: pd.DataFrame, task: str, labels: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """One row per item with its labels majority-consolidated, as integers.

    pragmata's own consolidation, as in `consolidated_prevalence`, returning the rows rather
    than one label's count. ``labels`` consolidates over a narrower label set, which is not
    the same as consolidating over all of them and reading fewer columns: a tied label takes
    its value from the row that matches every strict-majority label, so which labels take
    part decides which row that is. A task trained on fewer labels than it has
    (TRAINED_LABELS) needs its item labels to be the ones training sees. The narrowing is undone on the way out.
    """
    consolidate, Task = _pragmata_consolidate()
    from pragmata.core.schemas import eval_input

    labelled = frame.astype({column: "int64" for column in LABELS[task]})
    full = eval_input.LABEL_COLUMNS_BY_TASK[Task(task)]
    eval_input.LABEL_COLUMNS_BY_TASK[Task(task)] = tuple(labels or full)
    try:
        return consolidate(labelled, task=Task(task))
    finally:
        eval_input.LABEL_COLUMNS_BY_TASK[Task(task)] = full


def rep_seed(sidecar: dict, rep: int) -> int:
    """The seed of one repetition of an assignment: what the fold runs of that repetition
    are trained at, and where its deal started. Not necessarily what it was dealt at - a
    draw the training library would refuse is redrawn, and `deal_seeds` records that."""
    return int(sidecar["rep_seeds"][rep])


def load_folds(path: Path, rep: int = 0) -> tuple[pd.DataFrame, dict]:
    """One repetition of the fold assignment, and the provenance sidecar of the file.

    The file holds R partitions of the same records, one fold column each. This
    returns repetition ``rep`` alone, in FOLD_COLUMNS - a caller sees one partition and
    cannot read another's fold by accident. Repetition 0 is the primary one.

    Refused unless file and sidecar agree, the same discipline `require_fresh_staged_csv`
    applies to a staged CSV: the sidecar is required and its recorded sha256 must match the
    bytes on disk, because every consumer names the assignment by that hash. The shape is
    checked as well, in every repetition - one row per record, a fold in range, and one
    fold per query - since a hand-edited assignment that splits a query would otherwise
    leak silently.
    """
    shown = path.relative_to(ws.ROOT) if path.is_relative_to(ws.ROOT) else path
    rebuild = "  Build one with `make eval-folds`."
    if not path.exists():
        raise SystemExit(f"no fold assignment at {shown}.\n{rebuild}")
    sidecar_file = sidecar_path(path)
    if not sidecar_file.exists():
        raise SystemExit(f"{shown} has no {sidecar_file.name} beside it.\n{rebuild}")
    sidecar = json.loads(sidecar_file.read_text(encoding="utf-8"))
    if sidecar.get("output_sha256") != ws.sha256_file(path):
        raise SystemExit(
            f"{shown} does not match its sidecar - it changed after it was built.\n{rebuild}"
        )
    if sidecar.get("query_key_version") != QUERY_KEY_VERSION:
        raise SystemExit(
            f"{shown} was keyed under query key version "
            f"{sidecar.get('query_key_version', 1)}, and this code keys queries under "
            f"version {QUERY_KEY_VERSION}.\n  The two do not give one question one key, "
            f"so a record's fold cannot be looked up across them.\n{rebuild}"
        )

    if "repetitions" not in sidecar:
        raise SystemExit(
            f"{shown} holds a single partition: it was built before the folds were "
            f"repeated.\n{rebuild}"
        )
    repetitions = int(sidecar["repetitions"])
    if rep not in range(repetitions):
        raise SystemExit(
            f"{shown} has repetitions 0..{repetitions - 1}; there is no repetition {rep}."
        )

    folds = pd.read_csv(path, dtype={"record_uuid": str, "query_key": str})
    columns = [*FOLD_ID_COLUMNS, *(fold_column(r) for r in range(repetitions))]
    problems = []
    if list(folds.columns) != columns:
        problems.append(f"columns are {list(folds.columns)}, not {columns}")
    else:
        if folds["record_uuid"].duplicated().any():
            problems.append("a record_uuid appears twice")
        for column in columns[len(FOLD_ID_COLUMNS) :]:
            if not folds[column].isin(range(int(sidecar["k"]))).all():
                problems.append(f"{column} lies outside 0..{int(sidecar['k']) - 1}")
            if folds.groupby("query_key")[column].nunique().gt(1).any():
                problems.append(
                    f"a query_key is spread over more than one fold in {column}"
                )
    if problems:
        raise SystemExit(f"{shown} is not a fold assignment: {'; '.join(problems)}.")
    one = folds[[*FOLD_ID_COLUMNS, fold_column(rep)]]
    return one.rename(columns={fold_column(rep): "fold"}), sidecar


# What a fold run adds to its configuration to say WHICH run it is. They are left out of
# the configuration hash: the first two are per-run facts, and the seed is the one thing
# runs of the same configuration are meant to differ in.
_RUN_KEYS = ("raw_test_csv", "run_id", "random_seed")
_SEED_TRAINER_ARGS = ("seed", "data_seed")


def training_config_sha256(config: dict, trained_labels: list[str]) -> str:
    """sha256 naming a training configuration: what makes a model, the seed apart.

    Over the merged configuration exactly as it is handed to pragmata - checkpoint,
    sequence length, every `train_kwargs` value - and the labels trained, because
    grounding's narrowing changes the model and has no configuration key. Canonical JSON,
    sorted keys, so it is a function of the values and not of YAML layout.

    Two runs share a hash when they differ only in fold and seed, which is what makes K
    folds one cross-fit and a second seed a replicate. A changed epoch ceiling, batch size
    or threshold mode is another configuration and another hash - so a model trained under
    a rejected configuration cannot stand in for the pinned one's fold.
    """
    shaped = copy.deepcopy(config)
    kwargs = shaped.get("train_kwargs", {})
    for key in _RUN_KEYS:
        kwargs.pop(key, None)
    trainer_args = kwargs.get("trainer_args")
    if trainer_args is not None:
        for key in _SEED_TRAINER_ARGS:
            trainer_args.pop(key, None)
        if not trainer_args:
            del kwargs["trainer_args"]
    payload = {"config": shaped, "trained_labels": list(trained_labels)}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fold_run_id(task: str, rep: int, fold: int, seed: int, config_sha256: str) -> str:
    """The training run id of one fold run: `<task>-rep<r>-fold<k>-s<seed>-c<config
    hash, 8>`.

    tlmtc names a run directory after its run id and otherwise invents a random one. A
    cross-fit is K runs per task, per repetition of the folds, per seed, per configuration
    tried; they have to coexist in one directory, be found again by prediction, and never
    be mistaken for one another. So the id is a function of all five, and a run is found
    by deriving its id rather than by looking for the newest. The repetition is in it
    although a repetition has a seed of its own, because fold 2 of repetition 0 and fold 2
    of repetition 1 hold out different queries whatever seed either was trained at.
    """
    return f"{task}-rep{rep}-fold{fold}-s{seed}-c{config_sha256[:8]}"


def crossfit_id(task: str, rep: int, seed: int, config_sha256: str) -> str:
    """What stands in for an evaluator run id on an assembled cross-fitted prediction:
    `<task>-crossfit-rep<r>-s<seed>-c<config hash, 8>` - a fold run's id without the
    fold, because it is all K of one repetition (assemble_crossfit.py)."""
    return f"{task}-crossfit-rep{rep}-s{seed}-c{config_sha256[:8]}"


def is_cross_fitted(record: dict) -> bool:
    """Whether a prediction directory's workspace record is an assembled cross-fit's.

    The one test every reader of `prediction_outputs/` applies, so that "the annotated
    population" or "the corpus" as predicted by a single model - in-sample for most of
    what that model was trained on - is never taken where the cross-fitted prediction
    was meant, or the other way about. A record without the field is a single model's.
    """
    return record.get("cross_fitted") is True


def share_fold(record: dict) -> int | None:
    """The fold a prediction directory holds a share of, or None for a whole population.

    Read from what the prediction was made FROM - the fold its staged input was cut for -
    and not from the population its record names. Before a fold's share of the corpus had
    a population of its own it was filed as `corpus`, under `<run_id>-corpus`, and such
    directories exist: a fifth of the corpus that says it is the corpus. Its input still
    says which fold it was.
    """
    return (record.get("input_provenance") or {}).get("fold")


def recorded_fold_run_id(record: dict) -> str | None:
    """The id a fold run's own training record says it should have, or None if it cannot.

    Recomputed from the record's repetition, fold, seed, configuration and trained labels
    rather than read from a stored id, so the name is checked against what was trained: a
    directory renamed, or copied under another configuration's name, no longer matches its
    contents.
    """
    try:
        return fold_run_id(
            record["task"],
            int(record["rep"]),
            int(record["fold"]),
            int(record["seed"]),
            training_config_sha256(record["config"], record["trained_labels"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _assignment_fields(folds_path: Path, sidecar: dict, rep: int) -> dict:
    """What a staged file's sidecar records of the assignment that cut it, and of the
    repetition of it that did."""
    shown = folds_path.resolve()
    shown = shown.relative_to(ws.ROOT) if shown.is_relative_to(ws.ROOT) else shown
    return {
        "k": int(sidecar["k"]),
        "rep": rep,
        "rep_seed": rep_seed(sidecar, rep),
        "folds_csv": str(shown),
        "folds_sha256": sidecar["output_sha256"],
    }


def corpus_fold_resolver(folds_path: Path, rep: int):
    """The fold of ANY curated record in one repetition of the folds, annotated or not,
    and the fields naming the assignment.

    The assignment file lists the annotated records. The corpus is a superset, and a
    cross-fitted corpus prediction needs a fold for all of it, under one rule: an item is
    predicted by the model that did not train on its query. So, in order:

    1. a record the assignment lists has its fold in this repetition;
    2. a record it does not list, whose query it does, has that query's fold - another
       answer to an annotated question, which the models trained on that question must
       not predict;
    3. any other record gets a hash of the repetition's seed and its query key, modulo
       k: on the query, so two unannotated answers to one question share a fold too; by
       the repetition's seed, so that each repetition deals the unannotated corpus
       afresh as it deals the annotated queries afresh; and a pure function of the two,
       so the rule needs no list of the corpus to be reproduced. The seed is the
       repetition's own, `rep_seeds[r]`, and not the seed of the draw that was kept
       (`deal_seeds`): a rejected draw moves the annotated queries only, so no label
       has any part in where a never-annotated record falls.

    Step 1 comes before step 2 only for assignments built without a corpus, whose
    untraceable grounding records are keyed by record and not by query text.

    Returns ``resolve(record_uuid, query) -> (fold, "assignment" | "hash")`` and the
    sidecar fields. Those include the freeze of the ASSIGNMENT - the export it was built
    from, as its own sidecar stamps it - because a corpus share has no export of its own:
    the annotated items in it are held out by that assignment or not at all, so it is as
    citable as the assignment is, and is held to the pin through it.
    """
    folds, sidecar = load_folds(folds_path, rep)
    k = int(sidecar["k"])
    seed = rep_seed(sidecar, rep)
    by_record = dict(zip(folds["record_uuid"], folds["fold"]))
    by_query = dict(zip(folds["query_key"], folds["fold"]))

    def resolve(record_uuid: str, query: str) -> tuple[int, str]:
        key = query_key(query)
        listed = by_record.get(record_uuid, by_query.get(key))
        if listed is not None:
            return int(listed), "assignment"
        dealt = hashlib.sha256(f"{seed}\t{key}".encode()).hexdigest()
        return int(dealt, 16) % k, "hash"

    return resolve, {
        **_assignment_fields(folds_path, sidecar, rep),
        **{
            key: sidecar.get(key)
            for key in ("freeze_date", "canonical_freeze", "exports", "export_sha256")
        },
    }


def record_folds(
    folds_path: Path,
    exports: Path,
    pooled: dict[str, pd.DataFrame],
    stamp: dict,
    rep: int,
) -> tuple[pd.DataFrame, dict]:
    """One repetition of the assignment for a pooled export, indexed by record_uuid, and
    the fields naming it.

    Refused unless the assignment was built from THIS export, by content: the assignment's
    sidecar records the sha256 of the export files it was built from (export_sha256) and
    ``stamp`` - export_stamp of the tree being staged - carries the same hash of the tree
    in hand. A date would not do, and nor would the record ids: a re-export with a changed
    label keeps both and is still another export - what is trained on, and tested on,
    has changed under the same ids.

    Refused, too, unless the assignment covers the export: every pooled record must have
    a fold and every assigned record must be in the pool. A record without a fold would
    otherwise be dropped from training and from every held-out file alike, silently
    shrinking the population.

    The second value is what a staged file's sidecar records - ``k``, ``rep``,
    ``rep_seed``, ``folds_csv`` and ``folds_sha256`` - so that what was staged can be
    checked against the assignment later (require_current_folds), and so that a run
    trained on it knows its repetition's seed without the assignment beside it.
    """
    folds, sidecar = load_folds(folds_path, rep)
    fields = _assignment_fields(folds_path, sidecar, rep)
    shown = fields["folds_csv"]
    if sidecar.get("export_sha256") != stamp["export_sha256"]:
        raise SystemExit(
            f"{shown} was not built from the export at {exports}:\n"
            f"  it records export_sha256 {sidecar.get('export_sha256')},\n"
            f"  and this tree's files hash to   {stamp['export_sha256']}.\n"
            "  The same records with a changed label are a different export. Rebuild the "
            "assignment\n  from this tree (`make eval-folds`), or stage from the tree it "
            "was built on."
        )
    assigned = set(folds["record_uuid"])
    in_pool = set().union(*(set(frame["record_uuid"]) for frame in pooled.values()))
    if assigned != in_pool:
        raise SystemExit(
            f"{shown} does not cover the export at {exports}:\n"
            f"  {len(in_pool - assigned)} annotated record(s) have no fold, and "
            f"{len(assigned - in_pool)} assigned record(s) are not in the export.\n"
            "  Rebuild it: `make eval-folds`."
        )
    return folds.set_index("record_uuid"), fields


def require_current_folds(
    sidecar: dict, path: Path, rep: int, fold: int, rebuild: str
) -> None:
    """Refuse a fold-staged file that is for another fold or another repetition of the
    folds, or whose assignment has moved.

    Fold 2 of repetition 0 and fold 2 of repetition 1 are different sets of queries, so
    the repetition is checked exactly as the fold is, from the file's own sidecar and not
    from the directory it was found in.

    The fold-side twin of the freeze check in require_fresh_staged_csv, and the same silent
    gap: staging cuts the export by whatever assignment existed when it ran, the assignment
    is then rebuilt, and nothing downstream re-reads how the staged rows were chosen. The
    sidecar names the assignment by path and sha256, so both are re-read here.
    """
    shown = path.relative_to(ws.ROOT) if path.is_relative_to(ws.ROOT) else path
    if sidecar.get("rep") != rep:
        raise SystemExit(
            f"{shown} was staged for repetition {sidecar.get('rep')!r} of the folds, "
            f"not {rep}.\n{rebuild}"
        )
    if sidecar.get("fold") != fold:
        raise SystemExit(
            f"{shown} was staged for fold {sidecar.get('fold')!r}, not {fold}.\n{rebuild}"
        )
    folds_csv = ws.ROOT / str(
        sidecar.get("folds_csv")
    )  # absolute paths survive the join
    current = ws.sha256_file(folds_csv) if folds_csv.is_file() else None
    if current != sidecar.get("folds_sha256"):
        raise SystemExit(
            f"{shown} was cut by the fold assignment {sidecar.get('folds_sha256')},\n"
            f"  but {sidecar.get('folds_csv')} is now {current or 'absent'}. The folds "
            f"moved after staging.\n{rebuild}"
        )


# --- staged inputs: the freshness guard both model stages apply --------------------------


def sidecar_path(csv_path: Path) -> Path:
    """The provenance sidecar beside a staged CSV: ``<name>.csv.provenance.json``.

    Named once, here, because the writers and the guard below have to agree on it: a
    sidecar written under a name the guard does not look for would read as a missing
    sidecar, and one looked for under a name nothing writes would refuse every file.
    """
    return csv_path.with_suffix(".csv.provenance.json")


def require_fresh_staged_csv(
    path: Path,
    *,
    rebuild: str,
    population: str | None = None,
    check_freeze: bool,
    allow_noncanonical: bool = False,
) -> dict:
    """Refuse a staged CSV that has drifted from its sidecar or the pin; return the sidecar.

    Shared by both model stages - train_evaluators._training_csv and
    predict_evaluators.staged_csv are thin wrappers naming their own layout - because the
    gap is the same one on either side, and it is a silent one. Staging pools whatever
    freeze the pin named when it ran; the pin then moves, and nothing downstream re-reads
    the CSV's origin, so a run would train or predict on the previous export and say
    nothing. Hence: the sidecar is required, it must name the population asked for where
    there is one, its freeze_date must be the freeze this process resolved, and its
    recorded sha256 must match the bytes on disk. That last check also catches a
    half-written CSV from an interrupted staging run, and a hand-edited one.

    The order is deliberate: the sha256 is the only check that reads the whole file (the
    training CSVs run to tens of MB), so it is reached only by a CSV that is otherwise in
    order.

    Three things are the caller's rather than this function's, because they differ by
    stage rather than by rule:

    - ``rebuild``, the hint appended to every refusal. It names the command that would
      restage THIS file; a guard that says only "stale" leaves the operator to work out
      which staging target owns the path.
    - ``population``, checked against the sidecar when given. Prediction stages one
      directory per population and the directory name alone is not evidence of what is in
      it; training has one pooled CSV per task and no such key.
    - ``check_freeze``. Every training input is pooled from the frozen export, so a moved
      pin always makes it the previous dataset; on the prediction side the annotated
      population and the fold populations are, the whole corpus being pinned by the
      per-source sha256s and the curation-pin comparison in its own sidecar instead.
    - ``allow_noncanonical``. A file staged from any tree but the pinned freeze carries no
      freeze date (export_stamp) and is refused here, so that a development tree cannot
      be trained or predicted on by accident. This is the explicit way to do it on
      purpose; the null freeze date then travels into the run's own record.
    """
    if not path.exists():
        raise SystemExit(f"no staged CSV at {path.relative_to(ws.ROOT)}.\n{rebuild}")
    sidecar_file = sidecar_path(path)
    if not sidecar_file.exists():
        raise SystemExit(
            f"{path.relative_to(ws.ROOT)} has no {sidecar_file.name} beside it, so what it\n"
            f"  was staged from cannot be established.\n{rebuild}"
        )
    sidecar = json.loads(sidecar_file.read_text(encoding="utf-8"))

    if population is not None:
        staged_population = sidecar.get("population")
        if staged_population != population:
            raise SystemExit(
                f"{path.relative_to(ws.ROOT)} was staged as population "
                f"{staged_population!r}, not {population!r}.\n"
                "  The directory and its sidecar disagree, so neither names the rows.\n"
                f"{rebuild}"
            )

    if check_freeze:
        staged_freeze = sidecar.get("freeze_date")
        canonical = sidecar.get("canonical_freeze")
        if canonical is False and staged_freeze is None:
            if not allow_noncanonical:
                raise SystemExit(
                    f"{path.relative_to(ws.ROOT)} was staged from "
                    f"{sidecar.get('exports')}, which is not the pinned\n"
                    f"  freeze ({FREEZE_DATE}). Nothing trained or predicted from it is "
                    "citable. Pass --allow-noncanonical\n  (make: NONCANONICAL=1) to use "
                    f"it on purpose, or restage from the pinned freeze.\n{rebuild}"
                )
            print(
                f"note: {path.relative_to(ws.ROOT)} is from a non-canonical export "
                f"({sidecar.get('exports')}) - not citable.",
                file=sys.stderr,
            )
        elif canonical is not True:
            raise SystemExit(
                f"{path.relative_to(ws.ROOT)} does not say whether it was staged from "
                "the pinned freeze\n  (no canonical_freeze in its sidecar): it predates "
                f"that record, when any tree was stamped\n  with the pin.\n{rebuild}"
            )
        elif staged_freeze != FREEZE_DATE:
            raise SystemExit(
                f"{path.relative_to(ws.ROOT)} was pooled from freeze {staged_freeze!r}, but\n"
                f"  configs/eval/freeze.conf now pins {FREEZE_DATE!r}. Using it would\n"
                f"  publish the previous dataset under the current pin.\n{rebuild}"
            )

    recorded = sidecar.get("output_sha256")
    actual = ws.sha256_file(path)
    if recorded != actual:
        raise SystemExit(
            f"{path.relative_to(ws.ROOT)} does not match its sidecar.\n"
            f"  recorded {recorded}\n"
            f"  on disk  {actual}\n"
            f"  The file changed after staging, or the staging run did not finish.\n"
            f"{rebuild}"
        )
    return sidecar


# --- the pragmata eval side: which module answers, which pin, which GPU, which run -------
#
# Shared by the three model-stage scripts (train_evaluators, predict_evaluators,
# score_synthetic_predictions) plus evaluator_report. They live here rather than in one of
# them because all four have to make the same choice the same way, and the choice is about
# the environment rather than about a task's data.


def pragmata_eval():
    """The pragmata eval API, from wherever this environment has it.

    Two environments reach this, and they supply eval differently:

    - The CPU VM has ONE venv running both stages, where the installed pragmata is the
      annotation pin - a frozen commit with no eval module at all. Eval therefore comes from
      the PRAGMATA_EVAL_SRC checkout, shadowed onto sys.path; the in-process equivalent of the
      PYTHONPATH score_human_annotations.py hands its subprocess.
    - The GPU host trains and predicts inside a container against its own venv, where
      pragmata[eval] is installed outright from configs/eval/train-requirements.txt. There is
      only one pragmata there, so there is nothing to shadow, and PRAGMATA_EVAL_SRC generally
      does not even exist inside the container - only the workspace is mounted.

    So try the plain import first and shadow only if it has no eval module. Which one answered
    is printed rather than inferred, and returned as well, so a run's own provenance record can
    pin it: silently training or predicting against a different commit than the one a run claims
    is the failure this ordering could otherwise hide.

    Callers import it through here rather than at module scope so `--help` and the staging
    subcommands cost nothing.
    """
    try:
        import pragmata.api.eval as eval_api
        from pragmata.core.schemas.annotation_task import Task
    except ImportError:
        # The failed attempt left the ANNOTATION pin's `pragmata` package cached in
        # sys.modules. Adding the eval src to sys.path cannot dislodge it - the retry would
        # resolve against the stale package object and fail identically - so drop the
        # partially-imported tree first.
        for name in [
            n for n in sys.modules if n == "pragmata" or n.startswith("pragmata.")
        ]:
            del sys.modules[name]
        pin = ws.eval_pragmata()
        src = str(pin.src)
        if sys.path[0] != src:
            sys.path.insert(0, src)
        try:
            import pragmata.api.eval as eval_api
            from pragmata.core.schemas.annotation_task import Task
        except ImportError as exc:
            raise SystemExit(
                f"cannot import the eval API from {pin.src}: {exc}\n"
                "  On the GPU host, install pragmata[eval] from\n"
                "  configs/eval/train-requirements.txt instead - see docs/synthetic-evaluators.md."
            ) from exc

    package_dir = Path(eval_api.__file__).parent.parent
    print(f"pragmata eval API: {package_dir}", file=sys.stderr)
    # Its parent is <checkout>/src when shadowed and site-packages when installed - the same
    # value score_human_annotations.py records from the pin, and the shape ws.provenance's
    # `pragmata_src` expects, which asks git which checkout that tree belongs to. The
    # installed case belongs to none (the workspace's own repo does not count), so the sha
    # comes out null rather than borrowed from elsewhere.
    return eval_api, Task, package_dir.parent


def require_gpu(*, use_cpu: bool = False) -> None:
    """Refuse to start a run whose interpreter cannot see a GPU.

    Checked up front rather than left to fail later, because every way of getting this wrong
    surfaces a long way from its cause:

    - Inside the container the `make` default is `.venv/bin/python`, which is the HOST's venv
      on the mounted workspace and not the pinned training environment. On the driver
      the host had when this was written its cu130 torch could not see the GPU at all -
      is_available() False while nvidia-smi showed four A100s. Pass
      PY=<training venv>/bin/python either way.
    - On the host itself, GPU compute is disabled by site policy (CUDA_VISIBLE_DEVICES is
      blanked), so no interpreter there can train or predict regardless of its torch.

    Left to itself, the first symptom is a CUDA error raised inside tlmtc - for training,
    potentially after a long tokenisation pass. ``use_cpu`` is honoured as a deliberate escape
    hatch: nothing in configs/eval/training/ sets it, and prediction takes it from a flag.
    """
    if use_cpu:
        return
    import torch

    if torch.cuda.is_available():
        return
    raise SystemExit(
        f"this interpreter cannot see a GPU: torch {torch.__version__}, "
        f"cuda.is_available() False.\n"
        f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}\n"
        "  Inside the training container, point make at the training venv:\n"
        "    make eval-train TASK=<task> PY=~/train-venv/bin/python\n"
        "  On the GPU host outside a container, compute is disabled by site policy - launch a\n"
        "  container first. See docs/synthetic-evaluators.md."
    )


def require_clean_eval_pin(pin, *, allow_dirty: bool) -> dict:
    """git_describe() of the eval pragmata pin, refusing one that pins nothing.

    No SHA is worse than a dirty one: a dirty tree at least names the commit it drifted
    from, whereas a pin git cannot describe at all pins nothing. Both refuse here, and
    ``allow_dirty`` is the one deliberate way past either.

    Shared by the two scoring scripts, which publish numbers that have to be re-derivable
    from a commit of pragmata as well as of this workspace.
    """
    described = ws.git_describe(pin.repo)
    if described["sha"] is None and not allow_dirty:
        raise SystemExit(
            f"the pragmata pin at {pin.src} is not inside a git checkout of its own - the\n"
            f"numbers could not be reproduced from any SHA. Point PRAGMATA_EVAL_SRC at a\n"
            f"checkout's src/, or pass --allow-dirty to score anyway."
        )
    if described["dirty"] and not allow_dirty:
        raise SystemExit(
            f"pragmata pin at {pin.repo} has uncommitted changes - the numbers would not be\n"
            f"reproducible from its SHA. Commit/stash there, or pass --allow-dirty."
        )
    return described


def run_score_cli(
    pin, input_args: list[str], task: str, score_id: str, args, context: str
) -> Path:
    """Invoke `pragmata eval score` and return its report JSON path, freshness-checked.

    Shared by both scoring scripts - the human one passes ``["--path", <csv>]``, the
    synthetic one ``["--prediction-id", <id>]`` - so the load-bearing parts live exactly
    once: the PYTHONPATH shadow (the workspace venv's CLI with the eval pin's src
    shadowing the installed annotation pragmata, a frozen demo commit with no eval
    module), the base_dir choice (pragmata's tool-root PARENT, so data/, matching the
    existing data/annotation/ tree), and the mtime guard.

    The guard: the report path below is reconstructed from pragmata's output layout
    rather than reported by the CLI, and score_id is a slug reused run after run. If
    that layout ever moves while the CLI still exits 0, the guessed path would resolve
    to the PREVIOUS run's file and its stale numbers would be published under this
    run's provenance. A file older than the subprocess cannot be its output, so the
    clock is read before the run and the report must postdate it.
    """
    import subprocess
    import time

    env = dict(os.environ)
    env["PYTHONPATH"] = str(pin.src)
    command = [
        str(pin.bin),
        "eval",
        "score",
        *input_args,
        "--task",
        task,
        "--base-dir",
        str(ws.DATA_DIR),
        "--score-id",
        score_id,
        "--ci",
        str(args.ci),
        "--n-resamples",
        str(args.n_resamples),
        "--seed",
        str(args.seed),
        # Panel completeness is pragmata's job (#305): skip records n_panels_skipped
        # on the report; --all-panels accepts the bias instead.
        "--allow-incomplete-panels" if args.all_panels else "--skip-incomplete-panels",
    ]
    started = time.time()
    # check=False: the returncode is handled explicitly, to surface the CLI's own
    # error tail rather than a bare CalledProcessError.
    result = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()[-6:]
        raise SystemExit(f"eval score failed for {context}:\n  " + "\n  ".join(tail))
    report_path = ws.DATA_DIR / "eval" / "scores" / score_id / f"{task}_scores.json"
    if not report_path.exists() or report_path.stat().st_mtime < started:
        why = "no such file" if not report_path.exists() else "it predates the run"
        raise SystemExit(
            f"eval score reported success for {context}, but the report it should\n"
            f"  have written was not written by it ({why}):\n"
            f"    {report_path}\n"
            "  That path is reconstructed from pragmata's output layout, not reported by\n"
            "  the CLI. If the layout has moved, fix run_score_cli() rather than\n"
            "  publishing whatever file happens to sit there."
        )
    return report_path


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# The record train_evaluators.py leaves in every run directory. Named here because run
# resolution reads it: it is the only place a run says whether it is one fold of a cross-fit.
TRAIN_RECORD = "train_provenance.workspace.json"


def _evaluator_run(run_id: str, meta: dict) -> SimpleNamespace:
    """One evaluator run's identity, from the sidecars a completed run leaves behind.

    They say different things and callers need all of them. pragmata's
    ``pragmata_train.meta.json`` carries run_id, task and a timestamp - which is what run
    selection turns on. tlmtc's ``train_run_meta.json`` carries the model side, of which
    ``label_names`` is the load-bearing field downstream: a task can be trained on fewer
    labels than it has (TRAINED_LABELS), so what a prediction can possibly contain (and therefore whether it is scoreable at
    all) is decided there rather than by the task. Absent rather than empty when the file is
    missing, so a caller can tell "no labels" from "cannot say".

    This workspace's own ``train_provenance.workspace.json`` carries what the data was:
    ``fold`` is null for a single-model run and the held-out fold for a run of a cross-fit.
    That field - not the run's name - is what makes a run a fold run. ``train_record`` is
    None when the file is missing, which is a third state: a run that cannot say.
    """
    run_dir = TRAIN_OUTPUTS / run_id
    tlmtc_meta_path = run_dir / "train_run_meta.json"
    tlmtc_meta = _json(tlmtc_meta_path) if tlmtc_meta_path.is_file() else {}
    record_path = run_dir / TRAIN_RECORD
    train_record = _json(record_path) if record_path.is_file() else None
    return SimpleNamespace(
        run_id=run_id,
        run_dir=run_dir,
        meta=meta,
        tlmtc_meta=tlmtc_meta,
        label_names=tlmtc_meta.get("label_names"),
        train_record=train_record,
        fold=None if train_record is None else train_record.get("fold"),
    )


def _named_run(task: str, run_id: str) -> SimpleNamespace:
    """An explicitly named run, checked to exist and to be for this task."""
    meta_path = TRAIN_OUTPUTS / run_id / "pragmata_train.meta.json"
    if not meta_path.is_file():
        raise SystemExit(
            f"no evaluator run {run_id!r}: {meta_path} does not exist.\n"
            "  Trained runs live under data/eval/train_outputs/<run_id>/; on the CPU box\n"
            "  pull them first (make transfer-pull PREFIX=checkpoints)."
        )
    meta = _json(meta_path)
    if meta.get("task") != task:
        raise SystemExit(
            f"evaluator {run_id!r} was trained for task={meta.get('task')!r}, not {task!r}."
        )
    return _evaluator_run(run_id, meta)


def _no_record(run: SimpleNamespace) -> str:
    return (
        f"evaluator {run.run_id!r} has no {TRAIN_RECORD}, so whether it is one fold of a\n"
        "  cross-fit cannot be established. `make eval-train` writes that record into every\n"
        "  run directory; re-pull the run, or retrain it."
    )


def resolve_evaluator_run(task: str, run_id: str | None = None) -> SimpleNamespace:
    """The SINGLE-MODEL evaluator run to use for a task: run_id, run_dir, metas, label_names.

    Reads ``pragmata_train.meta.json`` directly rather than through pragmata, so the
    CPU-only consumers (evaluator_report's metrics table) need no eval module at all. It is
    the same file and the same rule pragmata's ``resolve_eval_train_run_id`` applies - latest
    by ``created_at`` with the run id as a deterministic tie-break, and an explicit run id
    checked against the task it was trained for. ``predict_labels`` re-resolves it anyway, so
    this is a pre-flight rather than a substitute: it lets a run print and record which
    evaluator it settled on BEFORE loading a model.

    **A fold run is never returned**, neither as "the latest" nor when named. One fold of a
    cross-fit trained on the other K-1 folds of the annotated data, so applied to the
    annotated population, the corpus, or a report on "the evaluator" it is a model scored
    largely on its own training items - and after a cross-fit the latest run for a task is
    always some fold's. Whether a run is a fold run is read from its own training record
    (see _evaluator_run); one without a record cannot say, and is treated as unusable
    rather than as safe. resolve_fold_run is the only way to a fold run.
    """
    if run_id is not None:
        run = _named_run(task, run_id)
        if run.train_record is None:
            raise SystemExit(_no_record(run))
        if run.fold is not None:
            raise SystemExit(
                f"evaluator {run_id!r} is fold {run.fold} of a cross-fit (its {TRAIN_RECORD}\n"
                "  says so): it trained on the other folds' items, so it can stand for no\n"
                "  population and no report but its own fold. Predict that with\n"
                f"    make eval-predict TASK={task} POPULATION=fold FOLD={run.fold}\n"
                "  or POPULATION=corpus-fold for that fold's share of the corpus. The K "
                "folds'\n  predictions reach a whole population only together:\n"
                f"    make eval-crossfit-assemble TASK={task}"
            )
        return run

    candidates = []
    fold_runs: list[str] = []
    unidentified: list[str] = []
    for meta_path in sorted(TRAIN_OUTPUTS.glob("*/pragmata_train.meta.json")):
        meta = _json(meta_path)
        if meta.get("task") != task:
            continue
        run = _evaluator_run(meta_path.parent.name, meta)
        if run.train_record is None:
            unidentified.append(run.run_id)
        elif run.fold is not None:
            fold_runs.append(run.run_id)
        else:
            candidates.append((meta.get("created_at", ""), run.run_id, run))
    if unidentified:
        print(
            f"note: not considered for {task} - no {TRAIN_RECORD}, so they cannot say "
            f"whether they are fold runs: {', '.join(unidentified)}",
            file=sys.stderr,
        )
    if not candidates:
        raise SystemExit(
            f"no single-model evaluator for task={task!r} under "
            f"{TRAIN_OUTPUTS.relative_to(ws.ROOT)}.\n"
            + (
                f"  {len(fold_runs)} fold run(s) of a cross-fit are there "
                f"({', '.join(fold_runs)}), and a fold run is never\n"
                '  taken as "the evaluator": each may predict only its own fold - '
                f"make eval-predict TASK={task} POPULATION=fold FOLD=<k> -\n"
                "  and `make eval-crossfit-assemble` puts the K predictions together."
                if fold_runs
                else "  Train one (make eval-train TASK=<task>) or pull the checkpoints."
            )
        )
    _created_at, _run_id, run = max(candidates, key=lambda c: c[:2])
    return run


def resolve_fold_run(task: str, run_id: str) -> SimpleNamespace:
    """A named run, required to be one fold of a cross-fit.

    The counterpart of resolve_evaluator_run: that one never returns a fold run, this one
    returns nothing else. WHICH fold it held out, under which assignment, is the caller's
    to compare with what it is about to predict (predict_evaluators.check_fold_run); this
    establishes only that the run's own training record says it held one out at all.
    """
    run = _named_run(task, run_id)
    if run.train_record is None:
        raise SystemExit(_no_record(run))
    if run.fold is None:
        raise SystemExit(
            f"evaluator {run_id!r} is a single-model run: it trained on a split of the "
            "whole annotated\n  pool, so every fold holds items it has seen. A fold is "
            "predicted only by the cross-fit\n  run that held it out - leave RUN_ID out "
            "and it is derived:\n"
            f"    make eval-predict TASK={task} POPULATION=<fold|corpus-fold> FOLD=<k>"
        )
    return run
