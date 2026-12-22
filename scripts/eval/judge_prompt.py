"""What the LLM judge is told: the judge configs, the prompt, and the few-shot examples.

The judge is a quick baseline for the fine-tuned evaluators, labelling the same items. A
baseline is only useful if it is well specified and can be rebuilt, so the prompt is
assembled from the task's own written specification rather than written here. In the order
the judge reads it:

1. the two guideline documents, verbatim and whole (`docs/annotation-guidelines/`);
2. the question wordings, field labels and answer options of the German annotation UI,
   imported from the annotation-pin pragmata installed in the venv - never transcribed;
3. one context paragraph: what the system is, who uses it, the item's programme area;
4. mechanics: which fields the item has, the output format, and what the documents refer
   to that the judge is not shown.

Everything under 3 and 4 is the German scaffold in `configs/eval/judge/prompt.de.yaml`, a
pin. What a label means is taken from 1 and 2 and not restated in the scaffold or in code,
so each label has one definition and every sentence of a prompt traces to a pinned source.
The answer's fields are the label identifiers themselves (ec.LABELS), so a reply maps to
labels without a translation step. See docs/synthetic-evaluators.md.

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

# The transcriptions of the two guideline documents of the annotation, keyed as the scaffold's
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

# What decides what the judge is shown and asked. Only a named variant may change one, so
# that a run filed as `<judge>-reference` is the reference and a run that differs from it
# says how in its name.
SWITCH_KEYS = (
    "few_shot",
    "reasoning",
    "full_record",
    "show_constraints",
    "joint",
)
# What a per-judge file may set: what names the model and how its endpoint is driven.
JUDGE_FILE_KEYS = (
    "model",
    "serving",
    "base_url_env",
    "api_key_env",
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
# Every key a merged judge config must carry, and no other: these files are pins, so a typo
# has to fail rather than silently fall back to a default nobody chose.
CONFIG_KEYS = (*JUDGE_FILE_KEYS[:4], *SWITCH_KEYS, *JUDGE_FILE_KEYS[4:])
# A variant's `at_least` block: values its switch needs as a minimum - room for the
# reasoning text, say. A floor, never an overwrite: a judge that already has more keeps it.
AT_LEAST = "at_least"
FLOOR_KEYS = ("max_tokens",)
# Request fields the client builds from config keys of their own. `extra_body` may not set
# them: it would send something other than what the config, and the record of it, says.
RESERVED_BODY_KEYS = (
    "model",
    "messages",
    "response_format",
    "logprobs",
    "top_logprobs",
    "temperature",
    "seed",
    "max_tokens",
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
    (`_reference.yaml`: zero-shot, primary content only, reasoning off, one label per
    request) and a per-judge file
    adds only what names the model and its endpoint. A variant (`_variants.yaml`) then
    changes one thing on top and applies to any judge. `judge` is a name under
    configs/eval/judge/ or a path to a YAML file.

    Returns the merged keys as attributes, plus `name` (the judge file's stem), `variants`
    (those applied, in `_variants.yaml`'s order whatever order they were asked for in),
    `values` (the merged mapping), `sha256` (of that mapping - what a run's behaviour
    depends on) and `files` (each contributing file with its own sha256).

    Each layer may set only what is its to set. A per-judge file sets endpoint and
    operation keys (JUDGE_FILE_KEYS) and none of the switches that decide what the judge is
    shown and asked (SWITCH_KEYS) - otherwise a file could turn the constraint hints off, or
    reasoning on, and still be filed as `<judge>-reference`. A variant sets switches, and
    may raise a value its switch needs under `at_least`, as a floor. `extra_body` may not
    set a request field the config already has a key for. The merged key set is checked
    exactly; the values are the endpoint's business and are checked only where this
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
    stray = [k for k in values if k not in CONFIG_KEYS]
    if stray:
        raise SystemExit(
            f"{shown(REFERENCE)} sets unknown judge config key(s): {', '.join(stray)}"
        )

    own = _read_yaml(path)
    switches = [k for k in own if k in SWITCH_KEYS]
    if switches:
        raise SystemExit(
            f"{shown(path)} sets {', '.join(switches)}, which decide what the judge is "
            "shown and asked.\n  A per-judge file names a model and its endpoint; only a "
            f"named variant ({shown(VARIANTS)}) may change those, so that a run filed as "
            "`reference` is the reference."
        )
    stray = [k for k in own if k not in JUDGE_FILE_KEYS]
    if stray:
        raise SystemExit(
            f"{shown(path)} sets unknown judge config key(s): {', '.join(stray)}"
        )
    values.update(own)

    set_by: dict[str, str] = {}
    floors: dict[str, int] = {}
    for name in applied:
        layer = dict(defined[name] or {})
        at_least = layer.pop(AT_LEAST, None) or {}
        stray = [k for k in layer if k not in SWITCH_KEYS]
        stray += [k for k in at_least if k not in FLOOR_KEYS]
        if stray:
            raise SystemExit(
                f"variant {name} in {shown(VARIANTS)} sets {', '.join(stray)}.\n  A "
                f"variant changes a switch ({', '.join(SWITCH_KEYS)}) and may raise "
                f"{', '.join(FLOOR_KEYS)} under `{AT_LEAST}`; nothing else."
            )
        for key, value in layer.items():
            # Two variants changing the same thing differently do not compose: the result
            # would depend on which was named last.
            if key in set_by and values[key] != value:
                raise SystemExit(
                    f"variants {set_by[key]} and {name} both set {key}, to different "
                    "values - they cannot be combined."
                )
            set_by[key] = name
            values[key] = value
        for key, floor in at_least.items():
            floors[key] = max(floor, floors.get(key, floor))
    missing = [k for k in CONFIG_KEYS if k not in values]
    if missing:
        raise SystemExit(
            f"{shown(path)} over {shown(REFERENCE)} leaves judge config key(s) unset: "
            f"{', '.join(missing)}"
        )
    for key in (
        "few_shot",
        "reasoning",
        "full_record",
        "show_constraints",
        "joint",
        "logprobs",
    ):
        if not isinstance(values[key], bool):
            raise SystemExit(f"{shown(path)}: {key} must be true or false")
    if not isinstance(values["extra_body"], dict):
        raise SystemExit(f"{shown(path)}: extra_body must be a mapping")
    reserved = [k for k in values["extra_body"] if k in RESERVED_BODY_KEYS]
    if reserved:
        raise SystemExit(
            f"{shown(path)}: extra_body sets {', '.join(reserved)}, which the request "
            "already carries from the judge config.\n  Set the config key of that name "
            "instead; extra_body is for arguments the config has no key for."
        )
    # Applied last, and only upwards. A key set to null is left out of the request
    # altogether, which no floor can raise.
    for key, floor in floors.items():
        if values[key] is not None:
            values[key] = max(values[key], floor)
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
    """Programme slug -> its written-out name, from the querygen specs.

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


def question_lines(task: str, ui: SimpleNamespace) -> dict[str, str]:
    """Each label's question as the prompt lists it: number, UI wording, answer field."""
    return {
        label: f"{number}. {wording} [{label}]"
        for number, (label, wording) in enumerate(ui.questions[task], start=1)
    }


def render_question(task: str, label: str, ui: SimpleNamespace, scaffold: dict) -> str:
    """What follows an item in a one-label request: the question to answer.

    The question's line exactly as the system prompt lists it. It comes after the item, as
    the last thing in the request, because it is the only part that differs between the
    requests of one item.
    """
    return "\n\n" + _fill(
        scaffold["item_question"], question=question_lines(task, ui)[label]
    )


def render_answers(task: str, labels: dict[str, int], ui: SimpleNamespace) -> str:
    """A set of answers in the judge's own output format (without the reasoning field)."""
    return json.dumps(
        {label: _answer(ui, bool(labels[label])) for label in ec.LABELS[task]},
        ensure_ascii=False,
    )


def response_schema(
    task: str, ui: SimpleNamespace, *, reasoning: bool, only: str | None = None
) -> dict:
    """The JSON schema of the judge's answer: one Ja/Nein per label, in UI order.

    The reasoning variant puts a free-text field FIRST, so that under structured output the
    model writes its reasoning before it commits to any label. `only` names the one label a
    request asks for; None is the `joint` variant's object of all of them.
    """
    properties: dict[str, dict] = {}
    if reasoning:
        properties[REASONING_FIELD] = {"type": "string"}
    for label in ec.LABELS[task]:
        if only in (None, label):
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
    """The system prompt for one task and variant - identical for every request of a run.

    The sections come in the order the opening line lists them: documents, questions (and,
    where configured, the UI's constraint hints), background, mechanics, and last the
    few-shot examples. The prompt states no precedence between them.

    Every question of the task is listed whichever way the answers are asked for. In the
    reference mode a request answers one of them, and which one is not said here but at
    the end of the item (render_question) - so this text, and the item's, are a common
    prefix of all of an item's requests, which a server's prefix cache can reuse.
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
    sections.append(
        f"# {heading['questions']}\n\n"
        + _fill(scaffold["questions_intro"], yes=ui.yes, no=ui.no)
        + "\n\n"
        + "\n".join(question_lines(task, ui).values())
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
    else:
        not_shown.append(
            _fill(
                scaffold["not_shown"]["supporting_field"],
                supporting_field=fields[SUPPORTING_FIELD[task]],
            )
        )
    described.append(f"{scaffold['not_shown_intro']} {'; '.join(not_shown)}.")
    sections.append(f"# {heading['input']}\n\n" + " ".join(described))

    label_fields = ", ".join(f'"{label}"' for label in ec.LABELS[task])
    how = {
        (True, False): "output_direct",
        (True, True): "output_reasoning",
        (False, False): "output_single",
        (False, True): "output_single_reasoning",
    }[(config.joint, config.reasoning)]
    output = _fill(
        scaffold[how],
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
