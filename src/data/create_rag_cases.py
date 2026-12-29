import json

from src.data.build_eval_set import load_excluded_cases, load_test_set
from src.data.data_utils import PROCESSED_CASES_DIR


def create_rag_dataset():

    excluded = load_excluded_cases()
    test_set = load_test_set()
    cases_to_remove = list(excluded) + test_set
    with (
        (PROCESSED_CASES_DIR / "cases.jsonl").open(encoding="utf-8") as f_in,
        (PROCESSED_CASES_DIR / "RAG_cases.jsonl").open("w", encoding="utf-8") as f_out,
    ):
        for line in f_in:
            if json.loads(line)["id"] not in cases_to_remove:
                f_out.write(line)
    print("Dataset for rag is created in data/processed/cases/RAG_cases.jsonl")


def main():
    create_rag_dataset()


if __name__ == "__main__":
    main()
