import json
from types import SimpleNamespace as NS

import pytest

from app import agent


class FakeClient:
    """Plays back replies. A dict is a tool call, a string is a final answer."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, str):
            return NS(choices=[NS(message=NS(content=r, tool_calls=None))])
        fn = NS(name=r["tool"], arguments=json.dumps(r.get("args", {})))
        call = NS(id="c1", function=fn, model_dump=lambda: {"id": "c1", "type": "function"})
        return NS(choices=[NS(message=NS(content="", tool_calls=[call]))])


def test_answer_with_tool_numbers_is_kept(video):
    c = FakeClient({"tool": "zone_stats"}, "Table 1 waited 25 seconds, from 0:05.")
    r = agent.ask(video(), "How long did table 1 wait?", c)
    assert r["answer"] == "Table 1 waited 25 seconds, from 0:05."
    assert r["proof"]["t"] == 30 and r["proof"]["boxes"]


def test_invented_number_is_retried_then_refused(video):
    c = FakeClient({"tool": "zone_stats"}, "It waited 99 seconds.", "It waited 98 seconds.")
    r = agent.ask(video(), "How long?", c)
    assert r["answer"] == agent.CANNOT_TELL and r["proof"] is None


def test_retry_can_fix_the_answer(video):
    c = FakeClient({"tool": "zone_stats"}, "It waited 99 seconds.", "It waited 25 seconds.")
    assert agent.ask(video(), "How long?", c)["answer"] == "It waited 25 seconds."


def test_answer_without_a_tool_is_refused(video):
    c = FakeClient("There are lots of people.", "There are lots of people.")
    assert agent.ask(video(), "Busy?", c)["answer"] == agent.CANNOT_TELL


def test_endless_tool_calls_stop(video):
    c = FakeClient(*[{"tool": "count_people"}] * 9)
    assert agent.ask(video(), "How many?", c)["answer"] == agent.CANNOT_TELL
    assert len(c.sent) == agent.MAX_STEPS


def test_bad_tool_or_arguments_do_not_crash(video):
    c = FakeClient({"tool": "nope"}, {"tool": "show_moment", "args": {"time": "x"}}, agent.CANNOT_TELL)
    assert agent.ask(video(), "Eh?", c)["answer"] == agent.CANNOT_TELL


def test_second_ask_uses_the_cache(video):
    vid = video()
    agent.ask(vid, "How many people?", FakeClient({"tool": "count_people"}, "At most 2 people."))
    r = agent.ask(vid, "  how many PEOPLE ", FakeClient())
    assert r["cached"] and r["answer"] == "At most 2 people."


@pytest.mark.parametrize(
    "answer,evidence,bad",
    [
        ("It took 1:34.", '{"t": "1:34"}', set()),
        ("About 3 people.", '{"average": 2.8}', set()),
        ("Three people.", '{"n": 3}', set()),
        ("Four people.", '{"n": 3}', {4}),
        ("No one came.", "{}", set()),
        ("1,200 cups", '{"n": 1200}', set()),
        ("Table 7", "question about table 7", set()),
    ],
)
def test_number_check(answer, evidence, bad):
    assert agent.unsupported_numbers(answer, evidence) == bad
