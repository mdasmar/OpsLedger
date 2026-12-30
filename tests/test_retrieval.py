import pytest

from retrieval import build_index, retrieve
from tools import FREE_RETURN_DAYS, RESTOCKING_PERCENT, RETURN_WINDOW_DAYS


@pytest.fixture(scope="module")
def index():
    return build_index()


def test_policy_sources(index):
    sections = index["sections"]
    assert len({s["file"] for s in sections}) == 10
    assert len(index["positions"]) == len(sections)
    for section in sections:
        assert section["citation"] == f"[{section['document']} § {section['heading']}]"
        assert section["text"]
    policies = {s["citation"]: s["text"] for s in sections}
    window = policies["[Refund Policy § Return window]"]
    assert f"through day {FREE_RETURN_DAYS}" in window
    assert f"through day {RETURN_WINDOW_DAYS}" in window
    assert f"{RESTOCKING_PERCENT}%" in policies["[Refund Policy § Original restocking rule]"]
    assert "1 July 2026" in policies["[Refund Addendum § Verified defect waiver]"]


@pytest.mark.parametrize("question, expected", [
    ("Does Enterprise pay a restocking fee after 14 days?", "[Account Tier Rules § Enterprise waiver]"),
    ("What if the item is defective after 20 days?", "[Refund Addendum § Verified defect waiver]"),
    ("Does Premium waive the fee?", "[Account Tier Rules § Standard and Premium]"),
    # Phase 4 regression: "Return an item" ranked first until we excluded link text from TF-IDF.
    ("What is the return window?", "[Refund Policy § Return window]"),
    ("How do I return an item?", "[Refund Policy § Return an item]"),
    ("Can I cancel a processing order?", "[Order Cancellation § Before dispatch]"),
    ("What if my order is in transit?", "[Shipping and SLA § In transit]"),
    ("What happens if I refund twice?", "[Refund Controls § Duplicate refunds]"),
])
def test_top_citation(index, question, expected):
    results = retrieve(question, index)
    assert results[0]["citation"] == expected
    assert results[0]["score"] > 0


def test_linked_exceptions(index):
    results = retrieve("What is the original restocking rule?", index, top_k=1)
    assert [s["source"] for s in results] == ["match", "reference", "reference"]
    assert [s["citation"] for s in results] == [
        "[Refund Policy § Original restocking rule]",
        "[Account Tier Rules § Enterprise waiver]",
        "[Refund Addendum § Verified defect waiver]",
    ]
    results = retrieve("What is the restocking fee?", index)
    assert len(results) == len({s["citation"] for s in results})


@pytest.mark.parametrize("question", [
    "", "the and or", "What is the capital of Peru?", "Can I get a refund in Bitcoin?",
    "Do you refund shipping costs?", "How long is the warranty?",
    "How many days does it take for my refund to reach my bank?",
])
def test_insufficient_evidence(index, question):
    assert retrieve(question, index) == []


@pytest.mark.parametrize("text, message", [
    ("# Policy\nNo heading", "Expected a title"),
    ("# Policy\n## Rule\n", "Empty"),
    ("# Policy\n## Rule\nFirst\n## Rule\nSecond", "Duplicate"),
    ("# Policy\n## Rule\nSee [Other § Missing]", "Unknown policy citation"),
])
def test_bad_source(tmp_path, text, message):
    (tmp_path / "policy.md").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        build_index(tmp_path)
