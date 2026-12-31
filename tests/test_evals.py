import json
from unittest.mock import Mock

import pytest

import evals
from agent import Evidence, Intent
from retrieval import build_index


@pytest.fixture(scope="module")
def index():
    return build_index()


def test_required_groups():
    assert len(evals.CASES) == 5
    assert evals.CASES.keys() == evals.CHECKS.keys()
    assert all(len(cases) == 3 for cases in evals.CASES.values())
    assert len({case[0] for group in evals.CASES.values() for case in group}) == 15


@pytest.mark.parametrize("group,case", [
    (group, case) for group, cases in evals.EXTRA_CASES.items() for case in cases
])
def test_extra_cases(index, group, case):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = Intent(
        action="refund", question="", use_previous_order=True
    )
    result = evals.run_case(group, case, index, llm)
    assert result["passed"], result


def test_full_score_breakdown(tmp_path, monkeypatch):
    monkeypatch.setattr(evals, "REPORTS", tmp_path)
    monkeypatch.setattr(evals, "build_llm", Mock())
    monkeypatch.setattr(evals, "run_case", lambda group, *args: {"group": group, "passed": group in evals.CASES})
    assert evals.main(include_extra=True) == 1
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["summary"]["Mandatory"] == "15/15"
    assert report["summary"]["Stretch"] == "0/20"
    assert report["summary"]["Overall"] == "15/35 (42.9%)"


def test_wrong_amount_fails(index):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = Intent(action="refund", question="")
    group = "Multi-turn maths"
    case = evals.CASES[group][0]
    assert evals.run_case(group, case, index, llm)["passed"]
    wrong = (*case[:-1], 143911)
    result = evals.run_case(group, wrong, index, llm)
    assert not result["passed"]
    assert result["actual"]["refund"] == 143910


def test_missing_citation_fails(index):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = [
        Intent(action="policy", question=""), Evidence(sections=[1])
    ]
    group = "Policy conflicts"
    case = list(evals.CASES[group][0])
    case[2] = "[Missing § Rule]"
    result = evals.run_case(group, case, index, llm)
    assert not result["passed"]
    assert result["actual"]["citation"] is None


def test_service_error_is_not_abstention(index):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = TimeoutError("private details")
    group = "Abstention"
    result = evals.run_case(group, evals.CASES[group][0], index, llm)
    assert result["actual"]["escalation"] == "service_error"
    assert not result["passed"]
    assert "private details" not in str(result)


def test_repeated_chaos_case_is_isolated(index, monkeypatch):
    monkeypatch.setattr("tools.sleep", Mock())
    group = "Chaos and idempotency"
    for _ in range(2):
        assert evals.run_case(group, evals.CASES[group][0], index, None)["passed"]


def test_failing_run_preserves_report(tmp_path, monkeypatch):
    monkeypatch.setattr(evals, "REPORTS", tmp_path)
    monkeypatch.setattr(evals, "build_llm", Mock())
    monkeypatch.setattr(evals, "run_case", Mock(side_effect=RuntimeError("private details")))
    assert evals.main() == 1
    report = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert report["summary"]["Overall"] == "0/15 (0.0%)"
    assert len(report["results"]) == 15
    assert "private details" not in str(report)
