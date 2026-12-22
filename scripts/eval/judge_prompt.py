"""What the LLM judge is told: the judge configs, the prompt, and the few-shot examples.

The judge is a baseline for the fine-tuned evaluators, labelling the same items from the
guidelines the human annotators were given. That comparison only means what it says if the
judge's rulebook is the annotators' rulebook, gaps included - so almost nothing in the
prompt is written here. In order of authority it is assembled from:

1. the two annotator documents, verbatim and whole (`docs/annotation-guidelines/`);
2. the question wordings, field labels and answer options of the German annotation UI,
   imported from the annotation-pin pragmata installed in the venv - never transcribed;
3. one context paragraph stating what the annotators already knew;
4. mechanics: which fields the item has, the output format, and what the documents mention
   that the judge is not shown.

Everything under 3 and 4 is the German scaffold in `configs/eval/judge/prompt.de.yaml`, a
pin. Nothing here defines, clarifies or exemplifies a label: a judge with a clearer rulebook
than the humans had is a different experiment. See docs/synthetic-evaluators.md.

Import with the same preamble as eval_common.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import sys
from pathlib import Path
from string import Template
from types import SimpleNamespace

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import workspace as ws

JUDGE_CONFIGS = ws.ROOT / "configs" / "eval" / "judge"
REFERENCE = JUDGE_CONFIGS / "_reference.yaml"
VARIANTS = JUDGE_CONFIGS / "_variants.yaml"
SCAFFOLD = JUDGE_CONFIGS / "prompt.de.yaml"
FEW_SHOT_IDS = JUDGE_CONFIGS / "few_shot_ids.yaml"

# The transcriptions of the two documents the annotators were handed, keyed as the scaffold's
# `document_titles` are. Read whole and passed through untouched.
GUIDELINES_DIR = ws.ROOT / "docs" / "annotation-guidelines"
GUIDELINE_FILES = {"intro": "intro-2026-05-15.md", "faq": "faq-2026-06-09.md"}

# The field the annotation UI showed collapsed beneath each task's two primary fields
# (pragmata's argilla_task_definitions: `_collapsible_field`). The fine-tuned evaluators
# never see it, so neither does the judge's main mode; the full-record mode adds it.
SUPPORTING_FIELD = {
    "retrieval": "generated_answer",
    "grounding": "query",
    "generation": "context_set",
}

# The free-text field the reasoning variant's answer object starts with.
REASONING_FIELD = "begruendung"

# Every key a merged judge config must carry, and no other: these files are pins, so a typo
# has to fail rather than silently fall back to a default nobody chose.
CONFIG_KEYS = (
    "model",
    "serving",
    "base_url_env",
    "api_key_env",
    "few_shot",
    "reasoning",
    "full_record",
    "show_constraints",
    "temperature",
    "seed",
    "max_tokens",
    "logprobs",
    "top_logprobs",
    "extra_body",
    "concurrency",
    "request_timeout_s",
    "max_attempts",
)
PLACEHOLDER_PREFIX = "PLACEHOLDER"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shown(path: Path) -> str:
    """A path for messages and records: workspace-relative where it can be."""
    path = path.resolve()
    return str(path.relative_to(ws.ROOT) if path.is_relative_to(ws.ROOT) else path)


# --- judge configs ------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def judge_names() -> list[str]:
    """The judges configs/eval/judge/ defines: one YAML each, shared files excluded."""
    return sorted(
        p.stem
        for p in JUDGE_CONFIGS.glob("*.yaml")
        if not p.name.startswith("_") and p not in (SCAFFOLD, FEW_SHOT_IDS)
    )


def load_judge_config(
    judge: str, variants: list[str] | tuple[str, ...] = ()
) -> SimpleNamespace:
    """One judge's configuration: the shared reference, its own file, then the variants.

    Several judges are reported side by side, so they share one reference configuration
    (`_reference.yaml`: zero-shot, primary content only, reasoning off) and a per-judge file
    adds only what names the model and its endpoint. A variant (`_variants.yaml`) then
    changes one thing on top and applies to any judge. `judge` is a name under
    configs/eval/judge/ or a path to a YAML file.

    Returns the merged keys as attributes, plus `name` (the judge file's stem), `variants`
    (those applied, in `_variants.yaml`'s order whatever order they were asked for in),
    `values` (the merged mapping), `sha256` (of that mapping - what a run's behaviour
    depends on) and `files` (each contributing file with its own sha256).

    The merged key set is checked exactly, and no layer may introduce a key the reference
    does not know. The values are the endpoint's business and are checked only where this
    workspace branches on them.
    """
    path = (
        Path(judge)
        if judge.endswith((".yaml", ".yml"))
        else JUDGE_CONFIGS / f"{judge}.yaml"
    )
    if not path.is_file():
        raise SystemExit(
            f"no judge config at {shown(path)}.\n"
            f"  Available: {', '.join(judge_names())}"
        )
    defined = _read_yaml(VARIANTS)
    unknown = [v for v in variants if v not in defined]
    if unknown:
        raise SystemExit(
            f"no variant named {', '.join(unknown)} in {shown(VARIANTS)}.\n"
            f"  Available: {', '.join(defined)}"
        )
    applied = [name for name in defined if name in variants]

    values = _read_yaml(REFERENCE)
    layers = [(path, _read_yaml(path))]
    layers += [(VARIANTS, defined[name]) for name in applied]
    set_by: dict[str, str] = {}
    for position, (source, layer) in enumerate(layers):
        stray = [k for k in layer if k not in CONFIG_KEYS]
        if stray:
            raise SystemExit(
                f"{shown(source)} sets unknown judge config key(s): {', '.join(stray)}"
            )
        for key, value in layer.items():
            # Two variants changing the same thing differently do not compose: the result
            # would depend on which was named last.
            if position and key in set_by and values[key] != value:
                raise SystemExit(
                    f"variants {set_by[key]} and {applied[position - 1]} both set {key}, "
                    "to different values - they cannot be combined."
                )
            if position:
                set_by[key] = applied[position - 1]
            values[key] = value
    missing = [k for k in CONFIG_KEYS if k not in values]
    if missing:
        raise SystemExit(
            f"{shown(path)} over {shown(REFERENCE)} leaves judge config key(s) unset: "
            f"{', '.join(missing)}"
        )
    for key in ("few_shot", "reasoning", "full_record", "show_constraints", "logprobs"):
        if not isinstance(values[key], bool):
            raise SystemExit(f"{shown(path)}: {key} must be true or false")
    if not isinstance(values["extra_body"], dict):
        raise SystemExit(f"{shown(path)}: extra_body must be a mapping")
    values = {key: values[key] for key in CONFIG_KEYS}
    return SimpleNamespace(
        name=path.stem,
        variants=applied,
        values=values,
        sha256=sha256_text(json.dumps(values, sort_keys=True, ensure_ascii=False)),
        files=[
            {"path": shown(p), "sha256": ws.sha256_file(p)}
            for p in (REFERENCE, path, VARIANTS)
        ],
        **values,
    )


def judge_id(config: SimpleNamespace) -> str:
    """The id a judge run's output is filed under: the judge, then the variants applied.

    `judge-<name>-reference` is the shared reference configuration; anything else names
    what was changed, so two variants of one judge can never be filed under one name.
    """
    return "-".join(["judge", config.name, *(config.variants or ["reference"])])


# --- the three sources the prompt is assembled from ---------------------------------------


def load_scaffold() -> dict:
    return yaml.safe_load(SCAFFOLD.read_text(encoding="utf-8"))


def load_guidelines(directory: Path = GUIDELINES_DIR) -> dict[str, SimpleNamespace]:
    """The two annotator documents: text exactly as on disk, with path and sha256."""
    documents = {}
    for key, name in GUIDELINE_FILES.items():
        path = directory / name
        if not path.is_file():
            raise SystemExit(
                f"no annotator document at {shown(path)}.\n"
                "  The judge prompt carries both documents verbatim, so it cannot be built "
                "without them.\n  They are committed under docs/annotation-guidelines/; "
                "--guidelines-dir names another copy."
            )
        documents[key] = SimpleNamespace(
            path=path,
            text=path.read_text(encoding="utf-8"),
            sha256=ws.sha256_file(path),
        )
    return documents


def _annotation_pin_sha() -> str:
    """The annotation-pin commit pyproject.toml names, which the installed pragmata must be."""
    pyproject = (ws.ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"pragmata\.git@([0-9a-f]{40})", pyproject)
    if not match:
        raise SystemExit("pyproject.toml names no pragmata git pin to check against.")
    return match.group(1)


def ui_catalog() -> SimpleNamespace:
    """The German annotation UI's strings, from the annotation-pin pragmata in the venv.

    Question wordings, field labels, the Ja/Nein options and the constraint messages are
    what the annotators read on screen, so they are imported from the package that built
    that screen. Two things could quietly substitute a different wording, and both refuse:

    - the installed pragmata is not the commit pyproject.toml pins - the GPU host's training
      venv, for one, installs the eval pin instead;
    - `pragmata` resolves to something other than the installed distribution - the eval pin
      shadowed onto sys.path, as the scoring scripts do on purpose.

    Question order is ec.LABELS', which mirrors the order the UI's questions were defined in
    (tests/eval/check_judge_prompt.py holds the two together).
    """
    installed = ws.pragmata_pin()["sha"]
    pinned = _annotation_pin_sha()
    if installed != pinned:
        raise SystemExit(
            f"the installed pragmata is commit {installed or '<not a git install>'}, not "
            f"the annotation pin {pinned}.\n"
            "  The judge prompt takes its question wording from the package that built the "
            "annotation UI.\n  Run with the workspace venv (make venv-setup), not the "
            "training venv."
        )
    from pragmata.core.annotation import locales
    from pragmata.core.annotation.locales.registry import get_catalog
    from pragmata.core.annotation.logical_constraints import LOGICAL_CONSTRAINTS
    from pragmata.core.schemas.annotation_task import Task

    package_dir = Path(locales.__file__).resolve().parents[3]
    distribution_dir = Path(
        str(importlib.metadata.distribution("pragmata").locate_file("pragmata"))
    ).resolve()
    if package_dir != distribution_dir:
        raise SystemExit(
            f"`pragmata` resolved to {package_dir}, not the installed annotation pin at "
            f"{distribution_dir}.\n"
            "  Something has shadowed it on sys.path (PYTHONPATH?); the judge prompt must "
            "read the annotation pin's UI catalogue."
        )

    catalog = get_catalog("de")
    first = Task(ec.TASKS[0])
    return SimpleNamespace(
        questions={
            task: [
                (label, catalog[(Task(task), "question", label)])
                for label in ec.LABELS[task]
            ]
            for task in ec.TASKS
        },
        fields={
            task: {
                name: catalog[(Task(task), "field", name)]
                for name in (*ec.TEXT_COLUMNS[task], SUPPORTING_FIELD[task])
            }
            for task in ec.TASKS
        },
        # One Ja/Nein pair serves every question (the catalogue fans it out per label).
        yes=catalog[(first, "label", f"{ec.LABELS[ec.TASKS[0]][0]}.yes")],
        no=catalog[(first, "label", f"{ec.LABELS[ec.TASKS[0]][0]}.no")],
        constraints={
            task: [
                {
                    "constraint_id": c.constraint_id,
                    "when_question": c.when_question,
                    "when_value": c.when_value,
                    "then_question": c.then_question,
                    "then_value": c.then_value,
                    "message": c.message,
                }
                for c in LOGICAL_CONSTRAINTS[Task(task)]
            ]
            for task in ec.TASKS
        },
        pragmata_sha=installed,
        locale_sha256=ws.sha256_file(Path(locales.__file__).parent / "de.yaml"),
    )


def programme_names() -> dict[str, str]:
    """Programme slug -> the name the annotators knew it by, from the querygen specs.

    The staged CSVs carry the slug (`source_domain`); the specs carry the written-out name,
    which is also what each programme's Argilla workspaces were named after.
    """
    names = {}
    specs = ws.ROOT / "configs" / "annotation" / "querygen_specs"
    for path in sorted(specs.glob("*.yaml")):
        if path.name.startswith("_") or path.stem.endswith("_edgecase"):
            continue
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        names[path.stem] = spec["spec"]["domain_context"]["domains"][0]
    return names


# --- rendering ----------------------------------------------------------------------------


def _fill(template: str, **values: str) -> str:
    return Template(template).substitute(**values)


def _answer(ui: SimpleNamespace, value: bool) -> str:
    return ui.yes if value else ui.no


def render_item(
    task: str,
    row: dict,
    ui: SimpleNamespace,
    scaffold: dict,
    programmes: dict[str, str],
    *,
    full_record: bool = False,
) -> str:
    """One item as the judge sees it: programme area, then the fields in UI order.

    The same rendering serves the item being judged and the few-shot examples. Field
    contents are passed through untouched between explicit delimiters, because a chunk or a
    context set is itself markdown and would otherwise run into the scaffold's own headings.
    """
    slug = row["source_domain"]
    if slug not in programmes:
        raise SystemExit(
            f"no programme name for source_domain {slug!r}: it has no querygen spec under "
            "configs/annotation/querygen_specs/."
        )
    parts = [_fill(scaffold["item_programme"], programme=programmes[slug])]
    for name in ec.TEXT_COLUMNS[task]:
        parts.append(f'<feld name="{ui.fields[task][name]}">\n{row[name]}\n</feld>')
    if full_record:
        name = SUPPORTING_FIELD[task]
        parts.append(
            f'<feld name="{ui.fields[task][name]}" rolle="{scaffold["supporting_role"]}">'
            f"\n{row[name]}\n</feld>"
        )
    return "\n\n".join(parts)


def render_answers(task: str, labels: dict[str, int], ui: SimpleNamespace) -> str:
    """A set of answers in the judge's own output format (without the reasoning field)."""
    return json.dumps(
        {label: _answer(ui, bool(labels[label])) for label in ec.LABELS[task]},
        ensure_ascii=False,
    )


def response_schema(task: str, ui: SimpleNamespace, *, reasoning: bool) -> dict:
    """The JSON schema of the judge's answer: one Ja/Nein per label, in UI order.

    The reasoning variant puts a free-text field FIRST, so that under structured output the
    model writes its reasoning before it commits to any label.
    """
    properties: dict[str, dict] = {}
    if reasoning:
        properties[REASONING_FIELD] = {"type": "string"}
    for label in ec.LABELS[task]:
        properties[label] = {"type": "string", "enum": [ui.yes, ui.no]}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def system_prompt(
    task: str,
    config: SimpleNamespace,
    ui: SimpleNamespace,
    scaffold: dict,
    guidelines: dict[str, SimpleNamespace],
    programmes: dict[str, str],
    *,
    examples: list[dict] | None = None,
) -> str:
    """The system prompt for one task and variant - identical for every item of a run.

    The sections follow the order of authority the opening line states: documents,
    questions (and, where configured, the UI's constraint hints), background, mechanics,
    and last the few-shot examples.
    """
    heading = scaffold["headings"]
    sections = [_fill(scaffold["opening"], task_title=scaffold["task_titles"][task])]

    documents = [f"# {heading['documents']}", scaffold["documents_intro"]]
    for key in GUIDELINE_FILES:
        documents.append(
            f'<unterlage titel="{scaffold["document_titles"][key]}">\n'
            f"{guidelines[key].text}\n</unterlage>"
        )
    sections.append("\n\n".join(documents))

    titles = dict(ui.questions[task])
    questions = [
        f"{number}. {wording} [{label}]"
        for number, (label, wording) in enumerate(ui.questions[task], start=1)
    ]
    sections.append(
        f"# {heading['questions']}\n\n"
        + _fill(scaffold["questions_intro"], yes=ui.yes, no=ui.no)
        + "\n\n"
        + "\n".join(questions)
    )

    if config.show_constraints and ui.constraints[task]:
        lines = [
            "- "
            + _fill(
                scaffold["constraint_line"],
                when_title=titles[c["when_question"]],
                when_answer=_answer(ui, c["when_value"]),
                then_title=titles[c["then_question"]],
                # The widget fires on the combination that BREAKS the rule.
                then_answer=_answer(ui, not c["then_value"]),
                message=c["message"],
            )
            for c in ui.constraints[task]
        ]
        sections.append(
            f"# {heading['constraints']}\n\n{scaffold['constraints_intro']}\n\n"
            + "\n".join(lines)
        )

    sections.append(f"# {heading['context']}\n\n{scaffold['context']}")

    fields = ui.fields[task]
    primary = " und ".join(f"„{fields[name]}“" for name in ec.TEXT_COLUMNS[task])
    described = [_fill(scaffold["input_main"], primary_fields=primary)]
    not_shown = [scaffold["not_shown"]["figures"], scaffold["not_shown"]["meeting"]]
    if config.full_record:
        described.append(
            _fill(
                scaffold["input_supporting"],
                supporting_field=fields[SUPPORTING_FIELD[task]],
            )
        )
    elif task == "retrieval":
        not_shown.append(scaffold["not_shown"]["generated_answer"])
    described.append(f"{scaffold['not_shown_intro']} {'; '.join(not_shown)}.")
    sections.append(f"# {heading['input']}\n\n" + " ".join(described))

    label_fields = ", ".join(f'"{label}"' for label in ec.LABELS[task])
    output = _fill(
        scaffold["output_reasoning" if config.reasoning else "output_direct"],
        label_fields=label_fields,
        reasoning_field=REASONING_FIELD,
        yes=ui.yes,
        no=ui.no,
    )
    sections.append(f"# {heading['output']}\n\n{output}")

    if examples:
        rendered = [f"# {heading['examples']}", scaffold["examples_intro"]]
        for number, example in enumerate(examples, start=1):
            rendered.append(
                f"## {_fill(scaffold['example_title'], number=str(number))}\n\n"
                + render_item(
                    task,
                    example["row"],
                    ui,
                    scaffold,
                    programmes,
                    full_record=config.full_record,
                )
                + f"\n\n{scaffold['example_answers']}\n"
                + render_answers(task, example["labels"], ui)
            )
        sections.append("\n\n".join(rendered))

    return "\n\n".join(sections)


# --- few-shot examples --------------------------------------------------------------------


def few_shot_keys(task: str) -> list[tuple[str, ...]]:
    """The item keys configs/eval/judge/few_shot_ids.yaml names for a task, in file order."""
    listed = yaml.safe_load(FEW_SHOT_IDS.read_text(encoding="utf-8")) or {}
    entries = listed.get(task) or []
    if not entries:
        raise SystemExit(
            f"{shown(FEW_SHOT_IDS)} names no {task} examples, so there is no few-shot "
            "variant to run for it yet."
        )
    keys = [tuple(str(entry[k]) for k in ec.ITEM_KEYS[task]) for entry in entries]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{shown(FEW_SHOT_IDS)} names a {task} item twice.")
    return keys


def few_shot_examples(task: str, exports: Path) -> list[dict]:
    """The named items with their human labels: [{key, row, labels}], in file order.

    Read from the export tree rather than the staged CSV, because staging strips the labels.
    Each item's annotators must agree on every label: the examples are meant to be the
    agreed calibration items, and requiring it means no consolidation rule decides what the
    judge is shown as the right answer.
    """
    keys = few_shot_keys(task)
    wanted = set(keys)
    found: dict[tuple[str, ...], dict] = {}
    for programme in ec.programmes(exports):
        frame = ec.submitted(ec.read_task(exports, programme, task))
        if frame.empty:
            continue
        item_keys = list(ec.ITEM_KEYS[task])
        for key, group in frame.groupby(item_keys):
            key = tuple(str(part) for part in key)
            if key not in wanted:
                continue
            labels = {}
            for label in ec.LABELS[task]:
                answers = set(group[label].astype(bool))
                if group[label].isna().any() or len(answers) != 1:
                    raise SystemExit(
                        f"few-shot item {'/'.join(key)} ({task}): its annotators disagree "
                        f"on {label}, or left it blank.\n  Examples must be unanimously "
                        f"labelled items - "
                        f"replace it in {shown(FEW_SHOT_IDS)}."
                    )
                labels[label] = int(answers.pop())
            first = group.iloc[0]
            row = {name: first[name] for name in ec.TEXT_COLUMNS[task]}
            row["source_domain"] = programme
            found[key] = {"key": key, "row": row, "labels": labels}
    absent = [key for key in keys if key not in found]
    if absent:
        raise SystemExit(
            f"{len(absent)} few-shot {task} item(s) named in {shown(FEW_SHOT_IDS)} have no "
            f"submitted response under {exports}: "
            + ", ".join("/".join(key) for key in absent[:3])
        )
    return [found[key] for key in keys]
