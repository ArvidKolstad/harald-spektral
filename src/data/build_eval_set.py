"""Script for building the evaluation set, where the model acts as the Hovrätt.

The model gets what the Hovrätt had in front of it:
- everything from the hyresnämnd: the parties' claims and arguments and the
  nämnd's decision and reasoning,
- from the Hovrätt decision: parties, case type, appealed decision and the
  sections with the parties' claims, arguments and evidence.

Hidden: the Hovrätt's own decision (HOVRÄTTENS AVGÖRANDE) and reasoning
(HOVRÄTTENS SKÄL and everything after it). The split is done by code from the
regex sections, and each case is checked automatically.

Gold answers, both derived by code from the Hovrätt's text:
- gold_label: what the Hovrätt did with the nämnd's decision on the main
  question, "faststallt" (upheld), "andrat" (changed) or "delvis_andrat"
  (changed in part). Side issues such as postponement of moving out, legal costs
  and procedural requests do not count. Mixed decisions, where parts are set
  aside or sent back, cannot be labelled by code and are left out.
- cited_provisions: the provisions of jordabalken 12 kap. and
  bostadsrättslagen that the Hovrätt cites in its reasoning, e.g. "JB 12:46".
  An empty list means the court cited no provision; leave such cases out when
  measuring citation accuracy.

Files in git (data/annotations/):
- excluded_cases.jsonl: cases outside the project, with the reason
- test_set.txt: the newest cases that are not excluded and pass all checks

Usage:
    python -m src.data.build_eval_set select [--size 20]
    python -m src.data.build_eval_set build     # data/processed/eval/eval_set.jsonl
"""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.data.build_interm_case_repr import load_intermediate
from src.data.data_utils import (
    INTERMEDIATE_CASES_DIR,
    PROCESSED_CASES_DIR,
    build_heading_pattern,
)
from src.data.parse_cases import heading_to_type

ANNOTATIONS_DIR = Path("data/annotations")
EXCLUDED_CASES_PATH = ANNOTATIONS_DIR / "excluded_cases.jsonl"
TEST_SET_PATH = ANNOTATIONS_DIR / "test_set.txt"
OUTPUT_PATH = PROCESSED_CASES_DIR.parent / "eval" / "eval_set.jsonl"
TEST_SET_SIZE = 20

# References to provisions, e.g. "12 kap. 46 § första stycket 10 jordabalken",
# "7 kap. 10 och 11 §§ bostadsrättslagen", "12 kap. 57-60 §§" or "12 kap. 42 §".
# The text after the § up to the end of the clause is searched for the law's
# name.
PROVISION_PATTERN = re.compile(
    r"(?P<chapter>\d+)\s*kap\.?\s*"
    r"(?P<sections>\d+\s*[a-z]?(?:\s*(?:,|och|[-–])\s*\d+\s*[a-z]?)*)\s*§§?"
    r"(?P<rest>[^.;()]{0,60})"
)
# "56 § andra stycket samma kapitel": the chapter of the previous reference
SAME_CHAPTER_PATTERN = re.compile(
    r"(?P<sections>\d+\s*[a-z]?)\s*§[^.;()§]{0,30}?samma\s+kap", re.IGNORECASE
)
LAW_NAMES = {
    "JB": re.compile(r"jordabalk|\bJB\b"),
    "BRL": re.compile(r"bostadsrättslag|\bBRL\b"),
    "OTHER": re.compile(
        r"rättegångsbalk|\bRB\b|förvaltningslag|hyresförhandlingslag|"
        r"nämndlag|lagen\s*\(",
        re.IGNORECASE,
    ),
}
# Rules on whether a decision may be appealed, not what the case is about
EXCLUDED_PROVISIONS = {"JB 12:70", "BRL 11:3"}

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

# A line shorter than this without ending punctuation is a heading, not a
# wrapped text line
MIN_WRAPPED_LINE_LENGTH = 60

# Hovrätt sections with the parties' own text
HIGHER_INPUT_SECTIONS = {
    "parties",
    "case_type",
    "appealed_decision",
    "claims",
    "arguments",
    "evidence",
}

# Formalities in the nämnd text that say nothing about the dispute
BOILERPLATE_PATTERNS = (
    re.compile(r"^HUR\s+MAN\s+ÖVERKLAGAR", re.IGNORECASE),
    re.compile(r"^Överklagan(?:de|deskrift)?\s+(?:ska|ställs)", re.IGNORECASE),
    re.compile(r"^I\s+avgörandet.*har\s+deltagit", re.IGNORECASE),
    re.compile(r"^Protokoll(?:et)?\s+(?:justerat|uppvisat)", re.IGNORECASE),
    re.compile(r"^Sammanträdet\s+(?:ropas\s+på|,?\s*som\s+pågick)", re.IGNORECASE),
    re.compile(r"^Parterna\s+får\s+tillfälle", re.IGNORECASE),
)

# Phrases that mean the Hovrätt's decision or reasoning is in the input
LEAK_PATTERNS = (
    re.compile(
        r"hovrätten\s+(?:avslår|bifaller|fastställer|undanröjer|ändrar|"
        r"avvisar|bedömer|finner|anser)",
        re.IGNORECASE,
    ),
    # Not "hovrättens beslut", which parties use about the coming decision
    # ("uppskov ... tre månader från hovrättens beslut")
    re.compile(r"hovrättens\s+(?:bedömning|avgörande|skäl)", re.IGNORECASE),
    # The Hovrätt deciding, not a party asking it to ("yrkat att hovrätten,
    # med ändring av hyresnämndens beslut, ska ...")
    re.compile(
        r"med\s+ändring\s+av\s+hyresnämndens\s+beslut\s+\w+\s+hovrätten", re.IGNORECASE
    ),
)

# Less text than this from the dispute itself (headings and parties not
# counted) is too little to decide the case on. Short is not the same as
# missing: ÖH_684-21 (about 1 400 characters) is a complete joint application.
MIN_BACKGROUND_CHARS = 1000


@dataclass
class Paragraph:
    instance: str  # "higher" or "lower"
    section: str  # regex section type, "preamble" before the first heading
    text: str
    is_heading: bool
    first_in_section: bool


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


def build_paragraphs(case_id: str) -> list[Paragraph]:
    text_higher, text_lower, _ = load_intermediate(INTERMEDIATE_CASES_DIR / case_id)

    paragraphs = []
    for instance, text in (("higher", text_higher), ("lower", text_lower)):
        previous_section = None
        for section, is_heading, paragraph_text in split_sections(text):
            paragraphs.append(
                Paragraph(
                    instance=instance,
                    section=section,
                    text=paragraph_text,
                    is_heading=is_heading,
                    first_in_section=not is_heading and previous_section != section,
                )
            )
            previous_section = None if is_heading else section
    return paragraphs


def load_excluded_cases() -> set[str]:
    with EXCLUDED_CASES_PATH.open("r", encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f}


def select_test_set(size: int = TEST_SET_SIZE) -> list[str]:
    """The newest cases that are not excluded and pass all checks."""
    excluded = load_excluded_cases()
    with (PROCESSED_CASES_DIR / "cases.jsonl").open("r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f]
    cases = [case for case in cases if case["id"] not in excluded]
    cases.sort(key=lambda case: (case["decision_date"] or "", case["id"]), reverse=True)

    case_ids = []
    for case in cases:
        if len(case_ids) == size:
            break
        problems = build_case(case["id"])["problems"]
        if problems:
            print(f"Skipping {case['id']}: {'; '.join(problems)}")
            continue
        case_ids.append(case["id"])

    TEST_SET_PATH.write_text("\n".join(case_ids) + "\n", encoding="utf-8")
    print(f"{len(case_ids)} newest cases saved in {TEST_SET_PATH}")
    return case_ids


def load_test_set() -> list[str]:
    return TEST_SET_PATH.read_text(encoding="utf-8").split()


def is_input(paragraph: Paragraph) -> bool:
    if paragraph.instance == "lower":
        return paragraph.section != "preamble" and not any(
            pattern.search(paragraph.text) for pattern in BOILERPLATE_PATTERNS
        )
    if paragraph.section == "case_type":
        # Only the case type itself, not e.g. "Hovrättens avgörande, se nästa sida"
        return paragraph.is_heading or paragraph.first_in_section
    return paragraph.section in HIGHER_INPUT_SECTIONS


def is_background(paragraph: Paragraph) -> bool:
    """Text about the dispute itself: not a heading and not the parties block."""
    return not paragraph.is_heading and paragraph.section not in (
        "parties",
        "case_type",
        "appealed_decision",
        "preamble",
    )


def gold_label(outcome: str) -> str | None:
    """What the Hovrätt did with the nämnd's decision, from the wording of
    HOVRÄTTENS AVGÖRANDE. None when the code cannot tell: no matching wording,
    or a mixed decision where parts are set aside or sent back."""
    if re.search(r"undanröj|återförvisa", outcome, re.IGNORECASE):
        return None
    partial = re.search(
        r"ändrar\s+hyresnämndens\s+beslut\s+(?:endast|bara)\s+på\s+så\s+sätt\s+att",
        outcome,
        re.IGNORECASE,
    )
    if partial:
        # Only a postponement of moving out is a side issue, the main
        # question is upheld (ÖH_11710-21). Not cut at the first period, since
        # initials like "L.P." contain periods.
        change = outcome[partial.end() : partial.end() + 80]
        return "faststallt" if "uppskov" in change else "delvis_andrat"
    if re.search(
        r"med\s+ändring\s+av\s+hyresnämndens\s+beslut", outcome, re.IGNORECASE
    ):
        return "andrat"
    if re.search(
        r"avslår\s+överklagande(?:t|na)|överklagande(?:t|na)?\s+avslås|"
        r"fastställer\s+hyresnämndens\s+beslut",
        outcome,
        re.IGNORECASE,
    ):
        return "faststallt"
    return None


def expand_sections(sections: str) -> list[str]:
    """ "10 och 11" -> ["10", "11"], "57-60" -> ["57", "58", "59", "60"],
    "18 d" -> ["18d"]."""
    expanded = []
    for part in re.split(r"\s*(?:,|och)\s*", sections):
        part = re.sub(r"\s+", "", part)
        bounds = re.fullmatch(r"(\d+)[-–](\d+)", part)
        if bounds and int(bounds.group(1)) < int(bounds.group(2)):
            expanded += [
                str(n) for n in range(int(bounds.group(1)), int(bounds.group(2)) + 1)
            ]
        else:
            expanded += [p for p in re.split(r"[-–]", part) if p]
    return expanded


def cited_provisions(reasoning: str, is_brl_case: bool) -> list[str]:
    """The provisions of jordabalken 12 kap. and bostadsrättslagen cited in a
    text, e.g. ["JB 12:35", "BRL 7:11"]. When the law is not named, 12 kap.
    means jordabalken, and in a bostadsrätt case other chapters mean
    bostadsrättslagen. Other laws are left out."""
    provisions = set()
    matches = sorted(
        [(m.start(), m) for m in PROVISION_PATTERN.finditer(reasoning)]
        + [(m.start(), m) for m in SAME_CHAPTER_PATTERN.finditer(reasoning)],
        key=lambda item: item[0],
    )
    law, chapter = None, None
    for _, match in matches:
        if "chapter" in match.groupdict():
            chapter = int(match.group("chapter"))
            named = [
                name
                for name, pattern in LAW_NAMES.items()
                if pattern.search(match.group("rest"))
            ]
            if named:
                law = named[0]
            elif chapter == 12:
                law = "JB"
            elif is_brl_case:
                law = "BRL"
            else:
                law = None
        if law is None or law == "OTHER" or (law == "JB" and chapter != 12):
            continue
        for section in expand_sections(match.group("sections")):
            provision = f"{law} {chapter}:{section}"
            if provision not in EXCLUDED_PROVISIONS:
                provisions.add(provision)
    return sorted(
        provisions,
        key=lambda p: [int(n) if n.isdigit() else n for n in re.split(r"(\d+)", p)],
    )


def build_case(case_id: str) -> dict:
    paragraphs = build_paragraphs(case_id)
    lower = [p for p in paragraphs if p.instance == "lower" and is_input(p)]
    higher = [p for p in paragraphs if p.instance == "higher" and is_input(p)]
    higher_sections = {p.section for p in paragraphs if p.instance == "higher"}

    background_chars = sum(len(p.text) for p in lower + higher if is_background(p))
    model_input = "\n\n".join(
        part
        for part in (
            "\n".join(p.text for p in higher),
            "HYRESNÄMNDENS BESLUT\n\n" + "\n".join(p.text for p in lower)
            if lower
            else "",
        )
        if part
    )

    def hovratt_text(section: str) -> str:
        return " ".join(
            p.text
            for p in paragraphs
            if p.instance == "higher" and p.section == section and not p.is_heading
        )

    outcome = hovratt_text("outcome")
    label = gold_label(outcome)
    all_text = " ".join(p.text for p in paragraphs)
    is_brl_case = bool(LAW_NAMES["BRL"].search(all_text))

    problems = []
    if "outcome" not in higher_sections:
        problems.append("no HOVRÄTTENS AVGÖRANDE heading found")
    if "reasons" not in higher_sections:
        problems.append("no HOVRÄTTENS SKÄL heading found")
    leaks = [
        m.group(0) for pattern in LEAK_PATTERNS for m in pattern.finditer(model_input)
    ]
    if leaks:
        problems.append(f"leak phrases: {leaks}")
    if not lower:
        problems.append("no hyresnämnd text")
    if background_chars < MIN_BACKGROUND_CHARS:
        problems.append(f"too little background ({background_chars} characters)")
    if label is None:
        problems.append("gold label unclear from HOVRÄTTENS AVGÖRANDE")

    return {
        "id": case_id,
        "input": model_input,
        "gold_label": label,
        "cited_provisions": cited_provisions(hovratt_text("reasons"), is_brl_case),
        "hovratt_outcome": outcome,
        "background_chars": background_chars,
        "problems": problems,
    }


def build_eval_set() -> list[dict]:
    cases = [build_case(case_id) for case_id in load_test_set()]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for case in cases:
            if not case["problems"]:
                json.dump(
                    {k: v for k, v in case.items() if k != "problems"},
                    f,
                    ensure_ascii=False,
                )
                f.write("\n")

    for case in cases:
        status = "OK " if not case["problems"] else "SKIP"
        print(
            f"{status} {case['id']:13} {case['gold_label'] or '-':13} "
            f"{', '.join(case['cited_provisions']) or '(none cited)'}"
            f"{'  ' + '; '.join(case['problems']) if case['problems'] else ''}"
        )
    n_ok = sum(not case["problems"] for case in cases)
    n_cited = sum(
        bool(case["cited_provisions"]) for case in cases if not case["problems"]
    )
    print(
        f"{n_ok}/{len(cases)} cases saved in {OUTPUT_PATH}, "
        f"{n_cited} with cited provisions"
    )
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    select_parser = commands.add_parser(
        "select", help="Pick the newest cases as test set"
    )
    select_parser.add_argument("--size", type=int, default=TEST_SET_SIZE)
    commands.add_parser("build", help="Build the evaluation set")
    args = parser.parse_args()

    if args.command == "select":
        select_test_set(args.size)
    else:
        build_eval_set()
