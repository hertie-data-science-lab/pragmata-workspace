#!/usr/bin/env python3
"""Checks on the LLM judge's prompt assembly. Plain asserts, no pytest:

    .venv/bin/python tests/eval/check_judge_prompt.py
    .venv/bin/python tests/eval/check_judge_prompt.py --show retrieval   # print a prompt

What it holds in place: the prompt is built from the two guideline documents (verbatim,
whole), the annotation-pin UI catalogue (imported, in UI order) and the scaffold file - and
from nothing else - and one request asks for one label, named after everything the requests
of an item share. Every item, export row and document used here is made up; no real data is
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
    names = jp.judge_names()
    assert names == ["hosted-a", "hosted-b", "open-large", "open-mid"], names
    reference = yaml.safe_load(jp.REFERENCE.read_text())
    assert (
        reference["few_shot"],
        reference["reasoning"],
        reference["full_record"],
        reference["joint"],
    ) == (False, False, False, False), (
        "the reference is zero-shot, direct, primary content only, one label per request"
    )
    for name in names:
        config = jp.load_judge_config(name)
        assert config.name == name and config.variants == []
        assert jp.judge_id(config) == f"judge-{name}-reference"
        assert config.model.startswith(jp.PLACEHOLDER_PREFIX), (
            "committed model ids stay placeholders until confirmed"
        )
        # What judges are compared on is the reference's, not restated per judge.
        own = yaml.safe_load((jp.JUDGE_CONFIGS / f"{name}.yaml").read_text())
        for key in (
            "few_shot",
            "reasoning",
            "full_record",
            "show_constraints",
            "joint",
            "seed",
        ):
            assert key not in own, f"{name}.yaml restates {key}"
            assert getattr(config, key) == reference[key]
    assert jp.load_judge_config("open-mid").logprobs is True
    assert jp.load_judge_config("hosted-a").logprobs is False

    # The three key sets partition the config: who may set what is not left to chance.
    assert set(jp.CONFIG_KEYS) == set(jp.SWITCH_KEYS) | set(jp.JUDGE_FILE_KEYS)
    assert not set(jp.SWITCH_KEYS) & set(jp.JUDGE_FILE_KEYS)
    assert set(reference) == set(jp.CONFIG_KEYS) - set(jp.JUDGE_FILE_KEYS[:4])

    # A variant changes one thing, for any judge, and the id says which.
    variants = yaml.safe_load(jp.VARIANTS.read_text())
    base = jp.load_judge_config("open-mid")
    for variant, changes in variants.items():
        floors = changes.get(jp.AT_LEAST, {})
        assert len(set(changes) - {jp.AT_LEAST}) == 1, f"{variant} changes one switch"
        for name in names:
            config = jp.load_judge_config(name, [variant])
            assert jp.judge_id(config) == f"judge-{name}-{variant}"
            plain = jp.load_judge_config(name)
            differing = {
                k for k in jp.CONFIG_KEYS if config.values[k] != plain.values[k]
            }
            raised = {k for k, floor in floors.items() if plain.values[k] < floor}
            assert differing == (set(changes) - {jp.AT_LEAST}) | raised, (
                name,
                variant,
                differing,
            )
        assert jp.load_judge_config("open-mid", [variant]).sha256 != base.sha256
    both = jp.load_judge_config("hosted-a", ["reasoning", "few-shot"])
    assert both.variants == ["few-shot", "reasoning"], (
        "ids must not depend on CLI order"
    )
    assert jp.judge_id(both) == "judge-hosted-a-few-shot-reasoning"
    assert both.few_shot and both.reasoning and not both.full_record
    everything = jp.load_judge_config("open-mid", list(variants))
    assert everything.variants == list(variants), "all variants combine"

    def refused(call, needle: str) -> None:
        try:
            call()
        except SystemExit as exc:
            assert needle in str(exc), exc
        else:
            raise AssertionError(f"expected a refusal mentioning {needle!r}")

    refused(lambda: jp.load_judge_config("open-mid", ["fewshot"]), "fewshot")
    refused(lambda: jp.load_judge_config("no-such-judge"), "open-mid")
    with tempfile.TemporaryDirectory() as tmp:
        endpoint = "model: m\nserving: s\nbase_url_env: A\napi_key_env: B\n"

        def judge_file(name: str, extra: str) -> str:
            path = Path(tmp) / f"{name}.yaml"
            path.write_text(endpoint + extra)
            return str(path)

        def refused_file(extra: str, needle: str) -> None:
            path = judge_file("refused", extra)
            refused(lambda: jp.load_judge_config(path), needle)

        refused_file("temprature: 0\n", "temprature")
        short = Path(tmp) / "short.yaml"
        short.write_text("model: m\n")
        refused(lambda: jp.load_judge_config(str(short)), "base_url_env")

        # "Reference" is enforceable: a per-judge file cannot change what the judge is
        # shown or asked and still be filed under the reference's name.
        for switch, value in (
            ("show_constraints", "false"),
            ("reasoning", "true"),
            ("few_shot", "true"),
            ("full_record", "true"),
            ("joint", "true"),
        ):
            refused_file(f"{switch}: {value}\n", "only a named variant")
        # ... while it may set what is the endpoint's: these all load, as the reference.
        own = jp.load_judge_config(
            judge_file(
                "own",
                "temperature: null\nseed: null\nmax_tokens: 8192\nlogprobs: false\n"
                "top_logprobs: null\nconcurrency: 2\nrequest_timeout_s: 60\n"
                "max_attempts: 2\nextra_body: {reasoning_effort: low}\n",
            )
        )
        assert jp.judge_id(own) == "judge-own-reference"

        # A variant's consequence is a floor: it raises a small budget and never lowers a
        # judge's own larger one.
        floor = variants["reasoning"][jp.AT_LEAST]["max_tokens"]
        assert base.max_tokens < floor
        assert jp.load_judge_config("open-mid", ["reasoning"]).max_tokens == floor
        assert own.max_tokens > floor
        roomy = jp.load_judge_config(judge_file("own", "max_tokens: 8192\n"))
        assert roomy.max_tokens == 8192
        assert (
            jp.load_judge_config(
                judge_file("own", "max_tokens: 8192\n"), ["reasoning"]
            ).max_tokens
            == 8192
        )
        unset = judge_file("unset", "max_tokens: null\n")
        assert jp.load_judge_config(unset, ["reasoning"]).max_tokens is None

        # extra_body cannot replace what the request takes from the config.
        for key in jp.RESERVED_BODY_KEYS:
            refused_file(f"extra_body: {{{key}: x}}\n", key)

        # Variants: only switches and floors, and two that disagree do not combine.
        scratch = Path(tmp) / "_variants.yaml"
        committed, jp.VARIANTS = jp.VARIANTS, scratch
        try:
            scratch.write_text("a: {reasoning: true}\nb: {reasoning: false}\n")
            refused(lambda: jp.load_judge_config("open-mid", ["a", "b"]), "reasoning")
            scratch.write_text("a: {temperature: 1}\n")
            refused(lambda: jp.load_judge_config("open-mid", ["a"]), "temperature")
            scratch.write_text("a: {reasoning: true, at_least: {concurrency: 9}}\n")
            refused(lambda: jp.load_judge_config("open-mid", ["a"]), "concurrency")
            scratch.write_text(
                "a: {reasoning: true, at_least: {max_tokens: 300}}\n"
                "b: {few_shot: true, at_least: {max_tokens: 200}}\n"
            )
            assert jp.load_judge_config("open-mid", ["a", "b"]).max_tokens == 300
        finally:
            jp.VARIANTS = committed
    print(
        "ok  configs: one reference, one file per judge, switches only by variant, "
        "floors, extra_body"
    )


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
    config = jp.load_judge_config("open-mid")

    def variant(*names: str):
        return jp.load_judge_config("open-mid", list(names))

    # The opening says what the task is and what follows; it states no precedence. (A
    # keyword guard on the German wording, no more: it catches the old sentence coming back.)
    assert "Reihenfolge" not in scaffold["opening"]
    assert "Maßgeblich" not in scaffold["opening"]
    # The instruction refers to the line appended to the item by the name that line has.
    announced = scaffold["item_question"].split(":")[0]
    for name in ("output_single", "output_single_reasoning"):
        assert f"„{announced}“" in scaffold[name], name
    every_variant = list(yaml.safe_load(jp.VARIANTS.read_text()))
    output_heading = f"# {scaffold['headings']['output']}"

    for task in ec.TASKS:
        prompt = build(task, config, ui, scaffold, guidelines, programmes)

        # Section order: documents, questions, background, mechanics.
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

        # What the judge is not shown is named for EVERY task, in the same form: the field
        # the UI offered collapsed beneath the two primary ones. Full record shows it.
        supporting = ui.fields[task][jp.SUPPORTING_FIELD[task]]
        mention = jp._fill(
            scaffold["not_shown"]["supporting_field"], supporting_field=supporting
        )
        input_section = prompt.split(f"# {scaffold['headings']['input']}")[1]
        input_section = input_section.split(f"# {scaffold['headings']['output']}")[0]
        assert mention in input_section, task
        full = build(task, variant("full-record"), ui, scaffold, guidelines, programmes)
        assert mention not in full
        assert (
            jp._fill(scaffold["input_supporting"], supporting_field=supporting) in full
        )

        # Both documents are in every prompt, whatever the variant.
        for name in every_variant:
            other = build(task, variant(name), ui, scaffold, guidelines, programmes)
            assert all(guidelines[key].text in other for key in jp.GUIDELINE_FILES)

        # The constraint hints follow the switch, and generation has none to show.
        has_hints = f"# {scaffold['headings']['constraints']}" in prompt
        assert has_hints == bool(ui.constraints[task]), task
        for constraint in ui.constraints[task]:
            assert constraint["message"] in prompt
        quiet = build(
            task, variant("no-constraints"), ui, scaffold, guidelines, programmes
        )
        assert f"# {scaffold['headings']['constraints']}" not in quiet
        assert all(c["message"] not in quiet for c in ui.constraints[task])

        # Every question is listed with its answer field, the label identifier, in UI order.
        labels = ec.LABELS[task]
        lines = jp.question_lines(task, ui)
        assert tuple(lines) == labels
        for number, (label, wording) in enumerate(ui.questions[task], start=1):
            assert lines[label] == f"{number}. {wording} [{label}]"
            assert prompt.count(lines[label]) == 1

        # The reference asks ONE label per request. Which one is not in the system prompt -
        # that is one text for all of an item's requests - but appended to the item: the
        # question's line exactly as it is listed. The schema has that one field.
        instruction = prompt.split(output_heading)[1]
        assert not any(f'"{label}"' in instruction for label in labels)
        assert jp.REASONING_FIELD not in prompt
        for label in labels:
            suffix = jp.render_question(task, label, ui, scaffold)
            assert suffix == "\n\n" + jp._fill(
                scaffold["item_question"], question=lines[label]
            )
            schema = jp.response_schema(task, ui, reasoning=False, only=label)
            assert list(schema["properties"]) == schema["required"] == [label]
            assert schema["properties"][label]["enum"] == [ui.yes, ui.no]
            assert schema["additionalProperties"] is False
        assert len(
            {jp.render_question(task, la, ui, scaffold) for la in labels}
        ) == len(labels)

        # Reasoning: the free-text field comes first, in the schema and the instruction,
        # and precedes the single label in each one-label request.
        reasoned = build(
            task, variant("reasoning"), ui, scaffold, guidelines, programmes
        )
        assert reasoned.split(output_heading)[0] == prompt.split(output_heading)[0]
        assert jp.REASONING_FIELD in reasoned.split(output_heading)[1]
        for label in labels:
            schema = jp.response_schema(task, ui, reasoning=True, only=label)
            assert list(schema["properties"]) == [jp.REASONING_FIELD, label]
            assert schema["required"] == [jp.REASONING_FIELD, label]

        # Joint: one change from the reference - the same prompt up to the output section,
        # which then names every label, and one schema with all of them in UI order.
        joint = build(task, variant("joint"), ui, scaffold, guidelines, programmes)
        assert joint.split(output_heading)[0] == prompt.split(output_heading)[0]
        listed = ", ".join(f'"{label}"' for label in labels)
        assert listed in joint.split(output_heading)[1]
        assert list(
            jp.response_schema(task, ui, reasoning=False)["properties"]
        ) == list(labels)
        schema = jp.response_schema(task, ui, reasoning=True)
        assert list(schema["properties"]) == [jp.REASONING_FIELD, *labels]
        both = build(
            task, variant("joint", "reasoning"), ui, scaffold, guidelines, programmes
        )
        assert jp.REASONING_FIELD in both and listed in both

        for names in ([], ["joint"]):
            check_nothing_of_our_own(
                task,
                build(task, variant(*names), ui, scaffold, guidelines, programmes),
                ui,
                scaffold,
                guidelines,
            )
    print(
        "ok  prompt: section order, no precedence rule, not-shown line for every task, "
        "one label\n    per request named after the item, constraint, reasoning and "
        "joint switches"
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
    pieces += [scaffold["task_titles"][task], scaffold["context"]]
    sentences = [
        scaffold[name]
        for name in (
            "opening",
            "documents_intro",
            "questions_intro",
            "constraints_intro",
            "constraint_line",
            "input_main",
            "not_shown_intro",
            "output_direct",
            "output_single",
        )
    ]
    for sentence in (*sentences, *scaffold["not_shown"].values()):
        # A scaffold sentence appears with its $placeholders filled, so match its fixed runs.
        pieces += [run for run in re.split(r"\$\w+", sentence) if run.strip()]
    for piece in sorted(pieces, key=len, reverse=True):
        rest = rest.replace(piece, " ")
    for label in ec.LABELS[task]:
        rest = rest.replace(label, "")
    rest = re.sub(r"\b(unterlage|titel|und|Ja|Nein)\b", "", rest)
    leftover = re.findall(r"[A-Za-zÄÖÜäöüß]{2,}", rest)
    assert not leftover, f"{task}: prompt text from no declared source: {leftover[:8]}"


def check_real_guidelines(directory: Path, ui, scaffold, programmes) -> None:
    guidelines = jp.load_guidelines(directory)
    config = jp.load_judge_config("open-mid")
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
            config = jp.load_judge_config("open-mid")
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
        help="Print the reference prompt (zero-shot, one label per request) for a "
        "made-up item of this task, and stop.",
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
        config = jp.load_judge_config("open-mid")
        guidelines = jp.load_guidelines(args.guidelines_dir)
        print("=== SYSTEM ===")
        print(build(args.show, config, ui, scaffold, guidelines, programmes))
        item = jp.render_item(args.show, ITEMS[args.show], ui, scaffold, programmes)
        for label in ec.LABELS[args.show]:
            print(f"\n=== USER (request for {label}) ===")
            print(item + jp.render_question(args.show, label, ui, scaffold))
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
