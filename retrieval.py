"""Local policy search. Build the index once and reuse it across questions."""

import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KB_DIR = Path(__file__).with_name("kb")
MIN_SCORE = 0.12
# These words alone are weak evidence when a question also contains unknown terms.
GENERAL_WORDS = {"refund", "refunds", "return", "returns", "shipping", "order", "item", "days"}


def citation(document: str, heading: str) -> str:
    return f"[{document} § {heading}]"


def load_sections(folder: Path = KB_DIR) -> list[dict]:
    """Read one # title and one or more ## sections from each Markdown file."""
    sections = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8-sig").strip()
        title, *blocks = re.split(r"^## ", text, flags=re.MULTILINE)
        if not title.startswith("# ") or not blocks or "\n" in title.strip():
            raise ValueError(f"Expected a title and sections in {path.name}")
        document = title[2:].strip()
        for block in blocks:
            heading, _, body = block.partition("\n")
            heading = heading.strip()
            body = body.strip()
            if not document or not heading or not body:
                raise ValueError(f"Empty title, heading or section in {path.name}")
            sections.append({
                "file": path.name,
                "document": document,
                "heading": heading,
                "citation": citation(document, heading),
                "text": body,
            })
    if not sections:
        raise ValueError("No Markdown policies found")
    return sections


def build_index(folder: Path = KB_DIR) -> dict:
    sections = load_sections(folder)
    positions = {section["citation"]: i for i, section in enumerate(sections)}
    if len(positions) != len(sections):
        raise ValueError("Duplicate policy citation")

    documents = []
    for section in sections:
        # Resolve explicit links once. A renamed heading must not silently lose a waiver.
        links = re.findall(r"\[[^\]\n]+ § [^\]\n]+\]", section["text"])
        for link in links:
            if link not in positions:
                raise ValueError(f"Unknown policy citation {link}")
        section["links"] = links
        # Repeat the heading to give its terms more weight than a passing mention.
        heading = section["heading"]
        body = section["text"]
        for link in links:
            body = body.replace(link, " ")
        documents.append(f"{section['document']} {heading} {heading} {body}")

    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform(documents)
    return {"sections": sections, "positions": positions, "vectorizer": vectorizer, "matrix": matrix}


def retrieve(question: str, index: dict, top_k: int = 3) -> list[dict]:
    """Rank up to top_k matches, then include their direct references once."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    vectorizer = index["vectorizer"]
    terms = set(vectorizer.build_analyzer()(question))
    # Ignore specific day numbers here. The eligibility tool handles date maths.
    words = {term for term in terms if not term.isdigit()} - {"does", "did", "doing"}
    known = words.intersection(vectorizer.vocabulary_)
    if not known or (words - known and not known - GENERAL_WORDS):
        return []
    if len(known) * 2 <= len(words):
        return []

    query = vectorizer.transform([question])
    scores = cosine_similarity(query, index["matrix"])[0]
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    matches = [i for i in ranked[:top_k] if scores[i] >= MIN_SCORE]
    selected = list(matches)
    for i in matches:
        for link in index["sections"][i]["links"]:
            position = index["positions"][link]
            if position not in selected:
                selected.append(position)

    results = []
    for i in selected:
        results.append({
            **index["sections"][i],
            "score": float(scores[i]),
            "source": "match" if i in matches else "reference",
        })
    return results
