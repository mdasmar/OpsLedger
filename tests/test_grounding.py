from unittest.mock import Mock

from agent import Evidence, Session, UNKNOWN, answer_policy, check_grounding
from retrieval import build_index, retrieve


def test_warranty_review_cannot_establish_duration():
    index = build_index()
    question = "How many months does the product warranty last?"
    results = retrieve(question, index)
    number = next(i for i, s in enumerate(results, 1) if s["heading"] == "Warranty review")
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = Evidence(sections=[number])
    trace = []
    assert answer_policy(question, index, llm, trace) == UNKNOWN
    assert trace[0]["chunks"][number - 1]["score"] > 0
    assert trace[-1]["supported"] is False


def test_exact_text_requires_selected_source():
    index = build_index()
    section = index["sections"][index["positions"]["[Refund Policy § Return window]"]]
    answer = section["text"] + " " + section["citation"]
    question = "How long can I return an order?"
    assert check_grounding(question, answer, [section], index)
    assert not check_grounding(question, answer, [], index)
    assert not check_grounding(question, answer + "\n\nUnsupported claim", [section], index)


def test_sessions_do_not_share_traces():
    first = Session()
    first.trace.append({"step": "private"})
    assert Session().trace == []
