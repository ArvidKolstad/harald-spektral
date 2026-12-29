"""Script for labelling every paragraph of the evaluation cases.

The regex section parser labels what it can (header, parties, case type,
appealed decision, the courts' decisions). Every other paragraph gets the label
TO_LABEL and is labelled by hand (or by an LLM in a chat, then reviewed).

Labels are not deterministic, so they are stored in git as
data/annotations/<id>.labels.jsonl (without the case text, which is rebuilt by
code). Labels are matched to paragraphs by a fingerprint (hash) of the text, not
by position, so a parser change only affects the paragraphs whose text changed.
Those come back as TO_LABEL.

Usage:
    python -m src.data.label_cases select            # pick the newest cases
    python -m src.data.label_cases export <id> [-o out.txt]
    python -m src.data.label_cases apply <id> <labels.json>
"""

import re
import json
import hashlib
import argparse
from collections import defaultdict, deque
from enum import StrEnum
from pathlib import Path
from dataclasses import dataclass, asdict

from src.data.data_utils import build_heading_pattern, INTERMEDIATE_CASES_DIR, \
    PROCESSED_CASES_DIR
from src.data.parse_cases import heading_to_type
from src.data.build_interm_case_repr import load_intermediate

ANNOTATIONS_DIR = Path("data/annotations")
TEST_SET_PATH = ANNOTATIONS_DIR / "test_set.txt"
TEST_SET_SIZE = 30
DEFAULT_ANNOTATOR = "claude-opus-5-5"


class Label(StrEnum):
    META = "META"
    FACTS = "FACTS"
    CLAIM = "CLAIM"
    ARGUMENT = "ARGUMENT"
    LOWER_DECISION = "LOWER_DECISION"
    COURT_REASONING = "COURT_REASONING"
    OUTCOME = "OUTCOME"
    BOILERPLATE = "BOILERPLATE"
    TO_LABEL = "TO_LABEL"


# Text written by or on behalf of a party. Only these can be flagged
# reveals_decision.
PARTY_LABELS = {Label.FACTS, Label.CLAIM, Label.ARGUMENT}

# Regex sections that are pure metadata
META_SECTIONS = {"preamble", "parties", "appealed_decision"}

# A line shorter than this without ending punctuation is a heading, not a
# wrapped text line
MIN_WRAPPED_LINE_LENGTH = 60

HEADING_PATTERN = build_heading_pattern()

# Page headers repeated on every page of a nämnd decision, e.g. "PROTOKOLL",
# "2022-06-02", "H 1274-22" or "2023-02-08 H 3466-22". Dropped after the first
# heading, so that sentences broken by a page break are joined again.
PAGE_HEADER_PATTERN = re.compile(
    r"""
    BESLUT
    |PROTOKOLL(?:\s+MED)?
    |HYRESNÄMNDEN(?:\s+I)?
    |(?:I\s+)?STOCKHOLM
    |Rotel\s+\d+
    |Aktbilaga\s+\d+
    |\d{4}-\d{2}-\d{2}
    |(?:\d{4}-\d{2}-\d{2}\s+)?(?:[A-ZÅÄÖ]{1,3}\s*)?\d{1,6}-\d{2}
    """,
    flags=re.VERBOSE,  # Case sensitive on purpose: only the upper-case headers
)


@dataclass
class Paragraph:
    para_id: str
    instance: str  # "higher" or "lower"
    section: str  # regex section type, "preamble" before the first heading
    text: str
    text_hash: str
    label: str
    source: str  # "code", an annotator name or "manual"
    reveals_decision: bool = False
    note: str | None = None


def split_sections(text: str) -> list[tuple[str, bool, str]]:
    """Split a text into (section, is_heading, paragraph) using the regex
    headings, merging lines that were wrapped mid-sentence in the PDF."""
    paragraphs: list[tuple[str, bool, str]] = []
    section = "preamble"
    last_line = ""

    for line in text.splitlines():
        line = line.strip()
        # Skip empty lines and lines with only bullets or dashes from the PDF
        if not re.search(r"\w", line):
            continue

        if section != "preamble" and PAGE_HEADER_PATTERN.fullmatch(line):
            continue

        match = HEADING_PATTERN.fullmatch(line)
        if match:
            section = heading_to_type(match.group("heading").strip())
            paragraphs.append((section, True, line))
            last_line = ""
            continue

        continues_previous = (
            paragraphs
            and not paragraphs[-1][1]
            and len(last_line) >= MIN_WRAPPED_LINE_LENGTH
            and not re.search(r"[.:;?!]$", last_line)
        )
        if continues_previous:
            previous_section, _, previous_text = paragraphs[-1]
            paragraphs[-1] = (previous_section, False, previous_text + " " + line)
        else:
            paragraphs.append((section, False, line))
        last_line = line

    return paragraphs


def code_label(instance: str, section: str, is_heading: bool, first_in_section: bool) -> str:
    if is_heading:
        return Label.BOILERPLATE
    if section in META_SECTIONS:
        return Label.META
    # Only the line right after SAKEN is the case type. In nämnd protocols the
    # rest of the text often follows without a new heading.
    if section == "case_type":
        return Label.META if first_in_section else Label.TO_LABEL
    if section == "outcome":
        return Label.OUTCOME if instance == "higher" else Label.LOWER_DECISION
    return Label.TO_LABEL


def build_paragraphs(case_id: str) -> list[Paragraph]:
    text_higher, text_lower, _ = load_intermediate(INTERMEDIATE_CASES_DIR / case_id)

    paragraphs = []
    for instance, text in (("higher", text_higher), ("lower", text_lower)):
        previous_section = None
        for index, (section, is_heading, paragraph_text) in enumerate(split_sections(text)):
            first_in_section = not is_heading and previous_section != section
            previous_section = None if is_heading else section
            paragraphs.append(Paragraph(
                para_id=f"{instance}_{index:03d}",
                instance=instance,
                section=section,
                text=paragraph_text,
                text_hash=hashlib.sha1(paragraph_text.encode("utf-8")).hexdigest()[:10],
                label=code_label(instance, section, is_heading, first_in_section),
                source="code",
            ))
    return paragraphs


def labels_path(case_id: str) -> Path:
    return ANNOTATIONS_DIR / f"{case_id}.labels.jsonl"


def load_labelled_case(case_id: str) -> list[Paragraph]:
    """Rebuild the paragraphs and put the stored labels on them, matched by
    instance and text fingerprint. Paragraphs whose text has no stored label
    (new or changed by the parser) keep their code label, often TO_LABEL.
    Identical texts in the same instance are matched in order."""
    paragraphs = build_paragraphs(case_id)
    if not labels_path(case_id).exists():
        return paragraphs

    stored: dict[tuple[str, str], deque] = defaultdict(deque)
    with labels_path(case_id).open("r", encoding="utf-8") as f:
        for row in map(json.loads, f):
            instance = row["para_id"].split("_")[0]
            stored[(instance, row["text_hash"])].append(row)

    for paragraph in paragraphs:
        rows = stored.get((paragraph.instance, paragraph.text_hash))
        if not rows:
            continue
        row = rows.popleft()
        paragraph.label = row["label"]
        paragraph.source = row["source"]
        paragraph.reveals_decision = row["reveals_decision"]
        paragraph.note = row["note"]

    return paragraphs


def select_test_set(size: int = TEST_SET_SIZE) -> list[str]:
    with (PROCESSED_CASES_DIR / "cases.jsonl").open("r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f]
    cases.sort(key=lambda case: (case["decision_date"] or "", case["id"]), reverse=True)
    case_ids = [case["id"] for case in cases[:size]]

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_SET_PATH.write_text("\n".join(case_ids) + "\n", encoding="utf-8")
    print(f"{len(case_ids)} newest cases saved in {TEST_SET_PATH}")
    return case_ids


def export_case(case_id: str) -> str:
    """Every paragraph with its label, in document order. Uses the stored
    labels if the case is labelled, otherwise the code labels and TO_LABEL."""
    labelled = labels_path(case_id).exists()
    paragraphs = load_labelled_case(case_id)

    lines = [f"# {case_id} ({'labelled' if labelled else 'not labelled'})"]
    for instance, title in (("higher", "HOVRÄTTEN"), ("lower", "HYRESNÄMNDEN")):
        lines += ["", f"=== {title} ===", ""]
        for paragraph in paragraphs:
            if paragraph.instance != instance:
                continue
            flag = "  [reveals_decision]" if paragraph.reveals_decision else ""
            lines.append(
                f"[{paragraph.para_id}] {paragraph.label}{flag}  "
                f"(section: {paragraph.section}, by: {paragraph.source})"
            )
            lines.append(paragraph.text)
            if paragraph.note:
                lines.append(f"  NOTE: {paragraph.note}")
            lines.append("")

    to_label = [p.para_id for p in paragraphs if p.label == Label.TO_LABEL]
    if labelled and to_label:
        lines.append(f"# Text changed since labelling, label again: {to_label}")
    counts = {label: sum(p.label == label for p in paragraphs) for label in Label}
    lines.append("# " + ", ".join(f"{label}: {n}" for label, n in counts.items() if n))
    return "\n".join(lines)


def apply_labels(case_id: str, labels_file: Path) -> None:
    """Apply labels written as
    {"annotator": ..., "labels": {para_id: label}, "reveals_decision": [para_id],
     "notes": {para_id: note}}
    using the para_ids from the latest export. Stored labels are kept for
    paragraphs not mentioned; a mentioned paragraph gets its label, flag and
    note from this file. Labels may also override code labels."""
    with labels_file.open("r", encoding="utf-8") as f:
        annotation = json.load(f)
    annotator = annotation.get("annotator", DEFAULT_ANNOTATOR)
    labels = annotation["labels"]
    reveals = set(annotation.get("reveals_decision", []))
    notes = annotation.get("notes", {})

    paragraphs = load_labelled_case(case_id)
    para_ids = {p.para_id for p in paragraphs}
    unknown = (set(labels) | reveals | set(notes)) - para_ids
    if unknown:
        raise ValueError(f"Unknown paragraph ids: {sorted(unknown)}")

    mentioned = set(labels) | reveals | set(notes)
    for paragraph in paragraphs:
        if paragraph.para_id not in mentioned:
            continue
        if paragraph.para_id in labels:
            label = Label(labels[paragraph.para_id])
            if label == Label.TO_LABEL:
                raise ValueError(f"{paragraph.para_id} labelled TO_LABEL")
            paragraph.label, paragraph.source = label, annotator
        paragraph.reveals_decision = paragraph.para_id in reveals
        paragraph.note = notes.get(paragraph.para_id)

    missing = [p.para_id for p in paragraphs if p.label == Label.TO_LABEL]
    if missing:
        raise ValueError(f"Not labelled: {missing}")
    flagged_non_party = [
        p.para_id for p in paragraphs
        if p.reveals_decision and p.label not in PARTY_LABELS
    ]
    if flagged_non_party:
        raise ValueError(f"reveals_decision only applies to party labels: {flagged_non_party}")

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    with labels_path(case_id).open("w", encoding="utf-8") as f:
        for paragraph in paragraphs:
            row = asdict(paragraph)
            for key in ("instance", "section", "text"):
                del row[key]  # Rebuilt by code, so not stored in git
            json.dump(row, f, ensure_ascii=False)
            f.write("\n")

    print(f"Labels for {case_id} saved in {labels_path(case_id)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    select_parser = commands.add_parser("select", help="Pick the newest cases as test set")
    select_parser.add_argument("--size", type=int, default=TEST_SET_SIZE)

    export_parser = commands.add_parser("export", help="Show paragraphs to label")
    export_parser.add_argument("case_id")
    export_parser.add_argument("-o", "--output", type=Path)

    apply_parser = commands.add_parser("apply", help="Store labels for a case")
    apply_parser.add_argument("case_id")
    apply_parser.add_argument("labels_file", type=Path)

    args = parser.parse_args()

    if args.command == "select":
        select_test_set(args.size)
    elif args.command == "apply":
        apply_labels(args.case_id, args.labels_file)
    else:
        text = export_case(args.case_id)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
