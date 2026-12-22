#!/usr/bin/env python3
"""Checks on the LLM judge's prompt assembly. Plain asserts, no pytest:

    .venv/bin/python tests/eval/check_judge_prompt.py
    .venv/bin/python tests/eval/check_judge_prompt.py --show retrieval   # print a prompt

What it holds in place: the prompt is built from the annotator documents (verbatim, whole),
the annotation-pin UI catalogue (imported, in UI order) and the scaffold file - and from
nothing else. Every item, export row and document used here is made up; no real data is
read unless `--guidelines-dir` (or the committed docs/annotation-guidelines/) supplies the
real documents, which are then checked for verbatim inclusion too.
"""

from __future__ import annotations

import argparse
import inspect
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import eval_common as ec
import judge_prompt as jp

# Made-up items, one per task, carrying every column a rendering can ask for.
ITEMS = {
    "retrieval": {
        "query": "Welche Empfehlungen gibt es zur Lesefoerderung in Grundschulen?",
        "chunk": "## Studie A\nDie Studie empfiehlt taegliche Lesezeiten von 20 Minuten.",
        "generated_answer": "Empfohlen werden taegliche Lesezeiten [1].",
        "source_domain": "bildung-und-next-generation",
    },
    "grounding": {
        "answer": "Empfohlen werden taegliche Lesezeiten [1].",
        "context_set": "[1] Studie A: Die Studie empfiehlt taegliche Lesezeiten.",
        "query": "Welche Empfehlungen gibt es zur Lesefoerderung in Grundschulen?",
        "source_domain": "bildung-und-next-generation",
    },
    "generation": {
        "query": "Welche Empfehlungen gibt es zur Lesefoerderung in Grundschulen?",
        "answer": "Empfohlen werden taegliche Lesezeiten [1].",
        "context_set": "[1] Studie A: Die Studie empfiehlt taegliche Lesezeiten.",
        "source_domain": "bildung-und-next-generation",
    },
}

STAND_IN = {
    "intro": "STAND-IN EINFUEHRUNG\n\nErste Zeile.\n\n# Ueberschrift im Dokument\n\nEnde A.\n",
    "faq": "STAND-IN FAQ\n\n## 1. Eine Frage?\n\nEine Antwort mit {Klammern} und $Zeichen.\n",
}


def stand_in_guidelines(directory: Path) -> dict:
    for key, name in jp.GUIDELINE_FILES.items():
        (directory / name).write_text(STAND_IN[key], encoding="utf-8")
    return jp.load_guidelines(directory)


def check_configs() -> None:
    for name in ("vllm-open-weights", "hosted"):
        config = jp.load_judge_config(name)
        assert config.name == name
        assert config.model.startswith(jp.PLACEHOLDER_PREFIX), (
            "committed model ids stay placeholders until confirmed"
        )
        assert jp.judge_id(config) == f"judge-{name}-zeroshot-direct"
        assert jp.judge_id(config, full_record=True).endswith("-fullrecord")
    assert jp.load_judge_config("vllm-open-weights").logprobs is True

    with tempfile.TemporaryDirectory() as tmp:
        values = yaml.safe_load((jp.JUDGE_CONFIGS / "hosted.yaml").read_text())
        variant = Path(tmp) / "variant.yaml"
        variant.write_text(
            yaml.safe_dump({**values, "few_shot": True, "reasoning": True})
        )
        assert jp.judge_id(jp.load_judge_config(str(variant))) == (
            "judge-variant-fewshot-reasoning"
        )
        typo = Path(tmp) / "typo.yaml"
        typo.write_text(yaml.safe_dump({**values, "temprature": 0}))
        try:
            jp.load_judge_config(str(typo))
        except SystemExit as exc:
            assert "temprature" in str(exc)
        else:
            raise AssertionError("an unknown config key must be refused")
    print("ok  configs: both load, ids name the variant, unknown keys are refused")


def check_ui_catalog(ui) -> None:
    """The wording is the installed annotation pin's, and the order is the UI's."""
    from pragmata.core.annotation import argilla_task_definitions, locales

    raw = yaml.safe_load((Path(locales.__file__).parent / "de.yaml").read_text("utf-8"))
    n_questions = 0
    for task in ec.TASKS:
        for label, wording in ui.questions[task]:
            assert wording == raw["questions"][task][label], (task, label)
            n_questions += 1
        for name, title in ui.fields[task].items():
            assert title == raw["fields"][task][name], (task, name)
    assert n_questions == 13
    assert (ui.yes, ui.no) == (
        raw["labels"]["yes_display"],
        raw["labels"]["no_display"],
    )

    # UI order, read off the code that built the Argilla datasets: the LabelQuestions and the
    # content fields appear in its source in the order the annotators saw them.
    source = inspect.getsource(argilla_task_definitions.build_task_settings)
    for task in ec.TASKS:
        body = source.split(f"def build_{task}()")[1].split("def build_")[0]
        questions = re.findall(r'rg\.LabelQuestion\(\s*name="(\w+)"', body)
        assert tuple(questions) == ec.LABELS[task], (task, questions)
        content = body.split("content_fields=[")[1].split("questions=[")[0]
        fields = re.findall(r'(?:name=|_collapsible_field\(\s*)"(\w+)"', content)
        assert tuple(fields) == (
            *ec.TEXT_COLUMNS[task],
            jp.SUPPORTING_FIELD[task],
        ), (task, fields)
        collapsed = re.findall(r'_collapsible_field\(\s*"(\w+)"', content)
        assert collapsed == [jp.SUPPORTING_FIELD[task]], (task, collapsed)
    print(
        "ok  UI catalogue: 13 questions and the field labels match de.yaml, in UI order"
    )


def build(task, config, ui, scaffold, guidelines, programmes, **kwargs) -> str:
    return jp.system_prompt(
        task, config, ui, scaffold, guidelines, programmes, **kwargs
    )


def check_prompt(ui, scaffold, guidelines, programmes) -> None:
    config = jp.load_judge_config("vllm-open-weights")
    for task in ec.TASKS:
        prompt = build(task, config, ui, scaffold, guidelines, programmes)

        # Authority order: documents, questions, background, mechanics.
        positions = [prompt.index(guidelines[key].text) for key in jp.GUIDELINE_FILES]
        positions += [prompt.index(wording) for _, wording in ui.questions[task]]
        positions += [
            prompt.index(scaffold["context"]),
            prompt.index(f"# {scaffold['headings']['input']}"),
            prompt.index(f"# {scaffold['headings']['output']}"),
        ]
        assert positions == sorted(positions), f"{task}: sections out of order"
        for other in ec.TASKS:
            if other != task:
                for _, wording in ui.questions[other]:
                    assert wording not in prompt, f"{task}: carries a {other} question"

        # What the judge is not shown: the generated answer, for retrieval's main mode only.
        mention = scaffold["not_shown"]["generated_answer"]
        assert (mention in prompt) == (task == "retrieval"), task
        full = build(
            task, config, ui, scaffold, guidelines, programmes, full_record=True
        )
        assert mention not in full
        assert (
            ui.fields[task][jp.SUPPORTING_FIELD[task]]
            in full.split(f"# {scaffold['headings']['input']}")[1]
        )

        # The constraint hints follow the switch, and generation has none to show.
        has_hints = f"# {scaffold['headings']['constraints']}" in prompt
        assert has_hints == bool(ui.constraints[task]), task
        for constraint in ui.constraints[task]:
            assert constraint["message"] in prompt
        config.show_constraints = False
        quiet = build(task, config, ui, scaffold, guidelines, programmes)
        config.show_constraints = True
        assert f"# {scaffold['headings']['constraints']}" not in quiet
        assert all(c["message"] not in quiet for c in ui.constraints[task])

        # Reasoning: the free-text field comes first in the schema and in the instruction.
        assert list(
            jp.response_schema(task, ui, reasoning=False)["properties"]
        ) == list(ec.LABELS[task])
        schema = jp.response_schema(task, ui, reasoning=True)
        assert list(schema["properties"]) == [jp.REASONING_FIELD, *ec.LABELS[task]]
        assert schema["properties"][ec.LABELS[task][0]]["enum"] == [ui.yes, ui.no]
        assert jp.REASONING_FIELD not in prompt
        config.reasoning = True
        assert jp.REASONING_FIELD in build(
            task, config, ui, scaffold, guidelines, programmes
        )
        config.reasoning = False

        check_nothing_of_our_own(task, prompt, ui, scaffold, guidelines)
    print(
        "ok  prompt: authority order, not-shown line, constraint and reasoning switches"
    )


def check_nothing_of_our_own(task, prompt, ui, scaffold, guidelines) -> None:
    """Remove everything the prompt was assembled from; only markup may be left over.

    This is the structural form of "no label definitions of our own": a sentence can reach
    the prompt only through a document, the UI catalogue or the scaffold file, so adding one
    in code fails here, and adding one to the scaffold shows up in that file's diff.
    """
    rest = prompt
    for key in jp.GUIDELINE_FILES:
        rest = rest.replace(guidelines[key].text, "")
    pieces = [wording for _, wording in ui.questions[task]]
    pieces += [c["message"] for c in ui.constraints[task]]
    pieces += list(ui.fields[task].values())
    pieces += list(scaffold["headings"].values())
    pieces += list(scaffold["document_titles"].values())
    pieces += list(scaffold["not_shown"].values())
    pieces += [scaffold["task_titles"][task], scaffold["context"]]
    for name in (
        "opening",
        "documents_intro",
        "questions_intro",
        "constraints_intro",
        "constraint_line",
        "input_main",
        "not_shown_intro",
        "output_direct",
    ):
        # A scaffold sentence appears with its $placeholders filled, so match its fixed runs.
        pieces += [run for run in re.split(r"\$\w+", scaffold[name]) if run.strip()]
    for piece in sorted(pieces, key=len, reverse=True):
        rest = rest.replace(piece, " ")
    for label in ec.LABELS[task]:
        rest = rest.replace(label, "")
    rest = re.sub(r"\b(unterlage|titel|und|Ja|Nein)\b", "", rest)
    leftover = re.findall(r"[A-Za-zÄÖÜäöüß]{2,}", rest)
    assert not leftover, f"{task}: prompt text from no declared source: {leftover[:8]}"


def check_real_guidelines(directory: Path, ui, scaffold, programmes) -> None:
    guidelines = jp.load_guidelines(directory)
    config = jp.load_judge_config("vllm-open-weights")
    for task in ec.TASKS:
        prompt = build(task, config, ui, scaffold, guidelines, programmes)
        for key, name in jp.GUIDELINE_FILES.items():
            on_disk = (directory / name).read_bytes().decode("utf-8")
            assert prompt.count(on_disk) == 1, f"{name} is not in the prompt verbatim"
    for key, document in guidelines.items():
        print(f"    {jp.GUIDELINE_FILES[key]}  sha256 {document.sha256}")
    print(
        f"ok  real guidelines from {directory}: both verbatim and whole in every prompt"
    )


def check_items(ui, scaffold, programmes) -> None:
    for task in ec.TASKS:
        item = jp.render_item(task, ITEMS[task], ui, scaffold, programmes)
        assert item.startswith("Programmbereich: Bildung und Next Generation")
        primary = [ui.fields[task][name] for name in ec.TEXT_COLUMNS[task]]
        assert re.findall(r'<feld name="([^"]+)"', item) == primary
        for name in ec.TEXT_COLUMNS[task]:
            assert f"\n{ITEMS[task][name]}\n" in item, (
                "field content must pass verbatim"
            )
        supporting = jp.SUPPORTING_FIELD[task]
        assert (
            ITEMS[task][supporting] not in item or supporting in ec.TEXT_COLUMNS[task]
        )
        full = jp.render_item(
            task, ITEMS[task], ui, scaffold, programmes, full_record=True
        )
        assert full.startswith(item)
        assert f'rolle="{scaffold["supporting_role"]}"' in full.removeprefix(item)
        assert ITEMS[task][supporting] in full.removeprefix(item)
    try:
        jp.render_item(
            "grounding",
            {**ITEMS["grounding"], "source_domain": "x"},
            ui,
            scaffold,
            programmes,
        )
    except SystemExit:
        pass
    else:
        raise AssertionError("an unknown programme must be refused, not rendered blank")
    print(
        "ok  items: programme area, UI field labels in UI order, supporting field marked"
    )


def check_few_shot(ui, scaffold, guidelines, programmes) -> None:
    """Examples come from an export tree by id, unanimous only, in the item's own format."""
    base = {"response_status": "submitted", "calibration": True}
    rows = []
    for record, answers in (("u1", (True, True)), ("u2", (True, False))):
        for annotator, helpful in zip(("a1", "a2"), answers):
            rows.append(
                {
                    **base,
                    "record_uuid": record,
                    "annotator_id": annotator,
                    "query": f"Frage {record}?",
                    "answer": f"Antwort {record}.",
                    "proper_action": True,
                    "response_on_topic": True,
                    "helpful": helpful,
                    "incomplete": False,
                    "unsafe_content": False,
                }
            )
    with tempfile.TemporaryDirectory() as tmp:
        exports = Path(tmp) / "exports"
        (exports / "gesundheit").mkdir(parents=True)
        pd.DataFrame(rows).to_csv(
            exports / "gesundheit" / "generation.csv", index=False
        )
        ids = Path(tmp) / "few_shot_ids.yaml"
        committed, jp.FEW_SHOT_IDS = jp.FEW_SHOT_IDS, ids
        try:
            ids.write_text("generation:\n  - {record_uuid: u1}\n")
            examples = jp.few_shot_examples("generation", exports)
            assert [e["key"] for e in examples] == [("u1",)]
            assert examples[0]["labels"]["helpful"] == 1
            config = jp.load_judge_config("vllm-open-weights")
            prompt = build(
                "generation",
                config,
                ui,
                scaffold,
                guidelines,
                programmes,
                examples=examples,
            )
            tail = prompt.split(f"# {scaffold['headings']['examples']}")[1]
            assert (
                jp.render_item(
                    "generation", examples[0]["row"], ui, scaffold, programmes
                )
                in tail
            )
            assert jp.render_answers("generation", examples[0]["labels"], ui) in tail
            assert '"helpful": "Ja"' in tail and '"incomplete": "Nein"' in tail

            ids.write_text("generation:\n  - {record_uuid: u2}\n")
            try:
                jp.few_shot_examples("generation", exports)
            except SystemExit as exc:
                assert "disagree" in str(exc)
            else:
                raise AssertionError("a non-unanimous example must be refused")

            ids.write_text("generation:\n  - {record_uuid: absent}\n")
            try:
                jp.few_shot_examples("generation", exports)
            except SystemExit as exc:
                assert "no\nsubmitted" in str(exc) or "no submitted" in str(exc)
            else:
                raise AssertionError(
                    "an example absent from the exports must be refused"
                )
        finally:
            jp.FEW_SHOT_IDS = committed

    try:
        jp.few_shot_keys("generation")
    except SystemExit:
        pass
    else:
        raise AssertionError(
            "the committed ids file is empty until examples are chosen"
        )
    print(
        "ok  few-shot: examples by id from the exports, unanimous only, same rendering"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--guidelines-dir",
        type=Path,
        default=jp.GUIDELINES_DIR,
        help="Where the two real annotator documents are (default: docs/annotation-guidelines/).",
    )
    ap.add_argument(
        "--show",
        choices=list(ec.TASKS),
        help="Print the zero-shot prompt for a made-up item of this task, and stop.",
    )
    args = ap.parse_args()

    ui = jp.ui_catalog()
    scaffold = jp.load_scaffold()
    programmes = jp.programme_names()
    have_real = all(
        (args.guidelines_dir / n).is_file() for n in jp.GUIDELINE_FILES.values()
    )

    if args.show:
        if not have_real:
            raise SystemExit(f"no annotator documents under {args.guidelines_dir}")
        config = jp.load_judge_config("vllm-open-weights")
        guidelines = jp.load_guidelines(args.guidelines_dir)
        print("=== SYSTEM ===")
        print(build(args.show, config, ui, scaffold, guidelines, programmes))
        print("\n=== USER ===")
        print(jp.render_item(args.show, ITEMS[args.show], ui, scaffold, programmes))
        return 0

    check_configs()
    check_ui_catalog(ui)
    with tempfile.TemporaryDirectory() as tmp:
        guidelines = stand_in_guidelines(Path(tmp))
        check_prompt(ui, scaffold, guidelines, programmes)
        check_items(ui, scaffold, programmes)
        check_few_shot(ui, scaffold, guidelines, programmes)
    if have_real:
        check_real_guidelines(args.guidelines_dir, ui, scaffold, programmes)
    else:
        print(
            f"SKIPPED  real guidelines: none under {args.guidelines_dir} "
            "(pass --guidelines-dir); the stand-in documents were checked instead"
        )
    print("all judge prompt checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
