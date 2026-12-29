"""Judge tests with a scripted fake model. No server, no network."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
import yaml

from noc_triage.eval import judge as judge_mod
from noc_triage.eval.judge import (CachedJudge, CacheMiss, check_judge, judge_run, load_labels,
                                   write_labels)
from noc_triage.eval.scorer import Rate

YES, NO = '{"reason":"same","correct":true}', '{"reason":"different","correct":false}'
TRUTHS = {"inc-1": NS(root_cause="link flap"), "inc-2": NS(root_cause="crc errors")}


class FakeClient:
    def __init__(self, *replies):
        self.requests, self._q = [], list(replies)
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        return NS(choices=[NS(message=NS(content=self._q.pop(0)))])


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "data" / "cache.json"


def rec(id, cause="x", status="ok"):
    return {"id": id, "status": status, "proposal": {"root_cause": cause}}


def test_verdict_is_cached_on_disk_and_replayed_offline(cache):
    client = FakeClient(NO)
    first = CachedJudge(client, "m", cache).root_cause_correct("a", "b")
    again = CachedJudge(None, "m", cache, offline=True).root_cause_correct("a", "b")
    assert first == again and not first.correct and len(client.requests) == 1


def test_offline_miss_raises_instead_of_calling_a_model(cache):
    client = FakeClient(YES)
    with pytest.raises(CacheMiss, match="make judge"):
        CachedJudge(client, "m", cache, offline=True).root_cause_correct("a", "b")
    assert client.requests == []


@pytest.mark.parametrize("change", ["model", "prompt", "expected", "candidate"])
def test_any_change_to_the_question_is_a_miss(cache, monkeypatch, change):
    CachedJudge(FakeClient(YES), "m", cache).root_cause_correct("a", "b")
    if change == "prompt":
        monkeypatch.setattr(judge_mod, "SYSTEM_PROMPT", "new rules")
    j = CachedJudge(None, "m2" if change == "model" else "m", cache, offline=True)
    with pytest.raises(CacheMiss):
        j.root_cause_correct("A" if change == "expected" else "a", "B" if change == "candidate" else "b")


@pytest.mark.parametrize("reply", ["yes", "{}", '{"reason":"r","correct":"true"}', "null", None])
def test_unusable_reply_is_an_error_and_not_cached(cache, reply):
    with pytest.raises(RuntimeError, match="unusable"):
        CachedJudge(FakeClient(reply), "m", cache).root_cause_correct("a", "b")
    assert not cache.exists()


def test_failed_run_is_wrong_without_asking_the_judge(cache):
    client = FakeClient(YES)
    verdicts = judge_run([rec("inc-1"), rec("inc-2", status="error")], TRUTHS,
                         CachedJudge(client, "m", cache))
    assert verdicts["inc-1"].correct and not verdicts["inc-2"].correct
    assert len(client.requests) == 1


def test_labels_start_blank_and_are_never_overwritten(tmp_path):
    path = tmp_path / "labels.yaml"
    assert write_labels([rec("inc-1", "cause: tricky # text"), rec("inc-2", status="error")], TRUTHS, path) == 1
    assert yaml.safe_load(path.read_text()) == [
        {"id": "inc-1", "expected": "link flap", "candidate": "cause: tricky # text", "correct": None}]
    with pytest.raises(ValueError, match="already exists"):
        write_labels([], TRUTHS, path)


def test_unfinished_labels_are_refused(tmp_path):
    path = tmp_path / "labels.yaml"
    with pytest.raises(ValueError, match="make labels"):
        load_labels(path)
    write_labels([rec("inc-1")], TRUTHS, path)
    with pytest.raises(ValueError, match="inc-1"):
        load_labels(path)
    path.write_text(path.read_text().replace("null", "true"))
    assert load_labels(path)[0]["correct"] is True


def test_a_judge_that_always_says_correct_is_exposed(cache):
    labels = [{"id": str(i), "expected": "a", "candidate": str(i), "correct": i != 0} for i in range(4)]
    result = check_judge(labels, CachedJudge(FakeClient(*[YES] * 4), "m", cache))
    assert result.overall == Rate(3, 4)       # looks fine
    assert result.wrong_caught == Rate(0, 1)  # is not
    assert [x["id"] for x, _ in result.disagreements] == ["0"]


def test_cache_file_is_readable_for_review(cache):
    CachedJudge(FakeClient(YES), "m", cache).root_cause_correct("a", "b")
    (entry,) = json.loads(cache.read_text()).values()
    assert entry == {"model": "m", "expected": "a", "candidate": "b", "correct": True, "reason": "same"}
