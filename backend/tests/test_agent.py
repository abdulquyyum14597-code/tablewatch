import json
from types import SimpleNamespace as NS

import groq
import httpx
import numpy as np
import pytest

from app import agent, numbers, tools
from app.tools import Scene, show_moment
from tests.conftest import TABLE, person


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
    assert r["proof"]["t"] == 5 and r["proof"]["boxes"]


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


def test_null_means_left_out(video):
    c = FakeClient({"tool": "zone_stats", "args": {"zone": None}}, "Table 1 waited 25 seconds.")
    assert agent.ask(video(), "How long was the wait?", c)["answer"] == "Table 1 waited 25 seconds."
    zone_stats = next(s["function"] for s in agent.SPECS if s["function"]["name"] == "zone_stats")
    assert zone_stats["parameters"]["properties"]["zone"]["type"] == ["string", "null"]


def test_answer_may_name_the_part_that_was_searched(video):
    c = FakeClient({"tool": "count_people", "args": {"end": 30}}, "In the first 30 seconds, at most 1 person is there.")
    assert agent.ask(video(), "How many in the first 30 seconds?", c)["answer"].startswith("In the first 30")


def test_backup_model_answers_when_the_main_one_is_used_up(video):
    c = FakeClient({"tool": "zone_stats"}, "Table 1 waited 25 seconds.")
    used = []

    def create(**kw):
        used.append(kw["model"])
        if kw["model"] == agent.TEXT_MODEL:
            raise groq.RateLimitError(
                "used up", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None
            )
        return c.create(**kw)

    client = NS(chat=NS(completions=NS(create=create)))
    assert agent.ask(video(), "How long?", client)["answer"] == "Table 1 waited 25 seconds."
    assert used[:2] == [agent.TEXT_MODEL, agent.BACKUP_MODEL]


def test_a_limit_per_minute_is_waited_for(video, monkeypatch):
    c = FakeClient({"tool": "zone_stats"}, "Table 1 waited 25 seconds.")
    waits, used = [], []
    monkeypatch.setattr(agent.time, "sleep", waits.append)

    def create(**kw):
        used.append(kw["model"])
        if len(used) == 1:
            r = httpx.Response(429, headers={"retry-after": "2"}, request=httpx.Request("POST", "http://x"))
            raise groq.RateLimitError("slow down", response=r, body=None)
        return c.create(**kw)

    client = NS(chat=NS(completions=NS(create=create)))
    assert agent.ask(video(), "How long?", client)["answer"] == "Table 1 waited 25 seconds."
    assert waits == [2.5] and set(used) == {agent.TEXT_MODEL}


def test_giving_up_without_a_tool_gets_one_more_chance(video):
    c = FakeClient(agent.CANNOT_TELL, {"tool": "zone_stats"}, "Table 1 waited 25 seconds.")
    assert agent.ask(video(), "How long?", c)["answer"] == "Table 1 waited 25 seconds."
    c = FakeClient(agent.CANNOT_TELL + " Prices are missing.", agent.CANNOT_TELL + " Prices are missing.")
    assert agent.ask(video("v2"), "How much money?", c)["answer"].endswith("Prices are missing.")


def test_second_ask_uses_the_cache(video):
    vid = video()
    agent.ask(vid, "How many people?", FakeClient({"tool": "count_people"}, "At most 2 people."))
    r = agent.ask(vid, "  how many PEOPLE ", FakeClient())
    assert r["cached"] and r["answer"] == "At most 2 people."


@pytest.mark.parametrize(
    "answer,result,ok",
    [
        ("It took 1:34.", {"t": "1:34"}, True),
        ("About 3 people.", {"average": 2.8}, True),
        ("Three people.", {"n": 3}, True),
        ("Four people.", {"n": 3}, False),
        ("No one came.", {}, True),
        ("Only one person came.", {"n": 3}, False),
        ("1,200 cups", {"n": 1200}, True),
        ("They waited twenty-five minutes.", {"wait": "25 seconds"}, False),
        ("They waited twenty-five seconds.", {"wait": "25 seconds"}, True),
        ("1 minute and 34 seconds", {"wait": "1 min 34 s"}, True),
        ("1\u202fmin\u202f34\u202fs", {"wait": "1 min 34 s"}, True),
        ("a 34\u2011second wait", {"wait": "34 seconds"}, True),
        ("At 45 seconds, 3 people are in view.", {"t": "0:45", "n": 3}, True),
        ("At 1 minute and 5 seconds she left.", {"t": "1:05"}, True),
        ("They waited 45 seconds.", {"t": "0:45"}, False),
        ("5 guests", {"t": "0:05"}, False),
        ("5 guests", {"person": "#5"}, False),
        ("#5 stayed longest", {"person": "#5"}, True),
        ("A dozen people", {"n": 3}, False),
        ("Fifteen people", {"n": 3}, False),
        ("45 cups", {"object": "45 cups", "n": 3}, False),
        ("4 people wear hats", {"reason": "4 people wear hats", "matches": 2}, False),
        ("One person was in view.", {"n": 3}, False),
        ("A single customer came.", {"n": 3}, False),
        ("One laptop is visible.", {"n": 2}, False),
        ("One of the guests left, and one of them sat down.", {}, True),
        ("50% of guests", {"n": 50}, False),
        ("Half the guests left.", {"n": 3}, False),
        ("They waited 3 and a half minutes.", {"n": 3}, False),
        ("Two thousand people", {"n": 2}, False),
        ("They waited an hour.", {"n": 1}, False),
        ("They waited half a minute.", {"wait": "30 seconds"}, True),
        ("The guest waited until 0:45.", {"from": "0:00", "to": "0:45"}, False),
        ("Staff came at 45 seconds.", {"from": "0:00", "to": "0:45"}, False),
        ("In the first 2 minutes, 3 people came.", {"to": "2:00", "n": 3}, True),
        ("Between 10 and 30 seconds, 3 people came.", {"from": "0:10", "to": "0:30", "n": 3}, True),
        ("From 0:10 to 0:30, 3 people came.", {"from": "0:10", "to": "0:30", "n": 3}, True),
        ("At the 45-second mark, 3 people sat.", {"t": "0:45", "n": 3}, True),
        ("At around 2 minutes, 3 people sat.", {"t": "2:00", "n": 3}, True),
        ("The wait was longest at 34 seconds.", {"wait": "34 seconds"}, True),
    ],
)
def test_number_check(answer, result, ok):
    assert (not numbers.unsupported(answer, numbers.evidence(result))) == ok


def test_area_names_are_not_numbers():
    assert not numbers.unsupported("Table 7 is empty.", set(), ["Table 7"])
    assert numbers.unsupported("Table 7 had 7 guests.", set(), ["Table 7"])
    assert not numbers.unsupported("Table\u202f7 is empty.", set(), ["Table 7"])
    assert numbers.unsupported("2 guests sat down.", set(), ["2"])


def test_number_in_the_question_is_not_evidence(video):
    c = FakeClient({"tool": "zone_stats"}, "Yes, 45 minutes.", "Yes, 45 minutes.")
    assert agent.ask(video(), "Did they wait 45 minutes?", c)["answer"] == agent.CANNOT_TELL


def test_refusal_with_a_reason_has_no_proof_and_is_not_cached(video):
    vid = video()
    c = FakeClient({"tool": "zone_stats"}, "I can’t tell from this video. No door is marked.")
    r = agent.ask(vid, "Who left?", c)
    assert r["answer"].endswith("No door is marked.") and r["proof"] is None
    assert agent.cached(vid, "Who left?") is None


def test_failed_tool_is_not_support_for_an_answer(video):
    c = FakeClient({"tool": "zone_stats", "args": {"zone": 5}}, "It is very busy.", "It is very busy.")
    assert agent.ask(video(), "Busy?", c)["answer"] == agent.CANNOT_TELL


def test_proof_follows_the_time_in_the_answer(video):
    c = FakeClient({"tool": "zone_stats"}, "The guest sat down at 0:05.")
    assert agent.ask(video(), "When did they sit?", c)["proof"]["t"] == 5


def test_doors_have_a_total_because_the_ai_may_not_add(video):
    boxes = person(1, 5, 8, x=0.2) + person(1, 8.2, 40, x=0.9) + person(2, 10, 13, x=0.2) + person(2, 13.2, 40, x=0.8)
    doors = [{"name": n, "kind": "door", "poly": TABLE["poly"]} for n in ("Door A", "Door B")]
    result = tools.zone_stats(Scene(video(boxes=boxes, zones=doors, staff=[])))[0]
    each = [z["entries"] for z in result["zones"]]
    assert each[0] > 0 and result["all_doors"]["entries"] == sum(each)
    assert "all_doors" not in tools.zone_stats(Scene("v1"), "Door A")[0]


def test_proof_of_a_door_answer_shows_a_door(video):
    door = {"name": "Entrance", "kind": "door", "poly": [[0.8, 0.5], [1.0, 0.5], [1.0, 1.0], [0.8, 1.0]]}
    boxes = person(1, 5, 50) + person(3, 20, 22, x=0.9) + person(3, 22.2, 50, x=0.6)
    c = FakeClient({"tool": "zone_stats"}, "1 person came in through the doors.")
    r = agent.ask(video(boxes=boxes, zones=[TABLE, door], staff=[]), "How many came in?", c)
    assert 19 <= r["proof"]["t"] <= 23


def test_proof_of_an_entry_is_not_an_exit(video):
    door = {"name": "Entrance", "kind": "door", "poly": [[0.8, 0.5], [1.0, 0.5], [1.0, 1.0], [0.8, 1.0]]}
    comes = person(3, 12, 14, x=0.9) + person(3, 14.2, 50, x=0.6)
    goes = person(4, 5, 40, x=0.7) + person(4, 40.2, 42, x=0.9)
    vid = video(boxes=comes + goes, zones=[door], staff=[])
    c = FakeClient({"tool": "zone_stats"}, "1 person came in.", {"tool": "zone_stats"}, "1 person left.")
    assert 11 <= agent.ask(vid, "How many came in?", c)["proof"]["t"] <= 15
    assert 39 <= agent.ask(vid, "How many left?", c)["proof"]["t"] <= 43


def test_proof_comes_from_the_tool_that_gave_the_count(video):
    c = FakeClient({"tool": "count_people"}, {"tool": "zone_stats"}, "At most 2 people are in view.")
    assert len(agent.ask(video(), "How many at most?", c)["proof"]["boxes"]) == 2


def test_a_moment_between_two_samples_has_people(video):
    s = Scene(video())
    assert tools.count_people(s, start=32.1, end=32.1)[0]["most_at_one_time"] == 2
    assert "error" in agent.run_tool(s, "count_people", '{"start": 90}', None)[0]


def test_backup_answers_are_not_kept(video):
    c = FakeClient({"tool": "zone_stats"}, "Table 1 waited 25 seconds.")
    make = c.chat.completions.create
    c.chat.completions.create = lambda **kw: NS(**vars(make(**kw)), model=agent.BACKUP_MODEL)
    vid = video()
    assert agent.ask(vid, "How long?", c)["proof"] and agent.cached(vid, "How long?") is None


def test_empty_picture_has_no_people(video):
    s = Scene(video(boxes=person(1, 0, 10)))
    assert show_moment(s, 30)[0]["people_in_view"] == 0


def test_every_face_in_a_close_up_is_blurred(monkeypatch):
    """Two people, no face found: the top of both must change and the lower part must not."""
    nobody = NS(predict=lambda *a, **k: [NS(keypoints=None, boxes=None)])
    monkeypatch.setattr(tools, "_pose", lambda: nobody)
    crop = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    out = tools.blur_faces(crop, [(0, 0, 100, 300), (100, 0, 200, 300)])
    assert out[:110].std() < 40 and (out[130:] == crop[130:]).all()


def test_one_face_found_twice_does_not_clear_a_second_person(monkeypatch):
    """Both finds are the left person's face, so the right person's head must be blurred as a whole."""
    face = [[50 + d, 30, 0.9] for d in (0, -8, 8, -14, 14)]
    twice = NS(
        keypoints=NS(data=np.array([face, face])), boxes=NS(xyxy=np.array([[0, 0, 100, 300], [60, 0, 200, 300]]))
    )
    monkeypatch.setattr(tools, "_pose", lambda: NS(predict=lambda *a, **k: [twice]))
    img = np.random.default_rng(0).integers(0, 255, (300, 200, 3), np.uint8)
    out = tools.blur_faces(img, [(0, 0, 100, 300), (90, 0, 200, 300)])
    assert (out[:110, 95:] != img[:110, 95:]).mean() > 0.9
    assert (out[130:] == img[130:]).all()


def test_common_things_use_the_main_model():
    names = {24: "backpack", 26: "handbag", 28: "suitcase", 41: "cup"}
    assert tools.common_ids("Bags", names) == [24, 26, 28]
    assert tools.common_ids("cup", names) == [41]
    assert tools.common_ids("menu", names) == []
