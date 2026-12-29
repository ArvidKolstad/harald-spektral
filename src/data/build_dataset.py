"""Complete pipeline of the dataset building process. From downloading to
parsing and saving as the final json representations.
"""

from src.data.build_interm_case_repr import build_intermediate
from src.data.create_rag_cases import create_rag_dataset
from src.data.download_cases import download_cases
from src.data.download_legislation import download_legislation, extract_chapter
from src.data.parse_cases import parse_cases_to_jsonl, parse_individual_cases_to_json
from src.data.parse_legislation import parse_legislation_chapter_to_jsonl


def build_dataset() -> None:
    print("Building legislation dataset...")
    legislation_text = download_legislation(save_txt=True, save_html=False)
    chapter_12_text = extract_chapter(legislation_text, chapter=12, save_txt=True)
    parse_legislation_chapter_to_jsonl(chapter_12_text)
    print()

    print("Building cases dataset...")
    download_cases()
    build_intermediate()
    parse_individual_cases_to_json()
    parse_cases_to_jsonl()
    create_rag_dataset()


if __name__ == "__main__":
    build_dataset()
