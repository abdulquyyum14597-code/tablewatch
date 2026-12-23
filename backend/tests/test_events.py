import pytest

from app import events
from tests.conftest import BLUE, RED, TABLE, clothes, person

POLY = TABLE["poly"]


def test_wait_is_from_sitting_down_to_first_staff_visit():
    boxes = person(1, 10, 100) + person(9, 70, 75)
    [e] = events.table_events(boxes, {9}, POLY)
    assert (e["start"], e["end"], e["wait_s"], e["most_guests"]) == (10, 100, 60, 1)


def test_lost_track_id_does_not_split_a_stay():
    boxes = person(1, 10, 40) + person(5, 43, 100) + person(9, 70, 75)
    [e] = events.table_events(boxes, {9}, POLY)
    assert e["wait_s"] == 60


def test_staff_who_walk_past_did_not_serve():
    [e] = events.table_events(person(1, 0, 60) + person(9, 20, 21), {9}, POLY)
    assert e["wait_s"] is None


def test_customer_who_walks_past_is_not_seated():
    assert events.table_events(person(1, 0, 5), set(), POLY) == []


def test_two_groups_are_two_stays():
    boxes = person(1, 0, 30) + person(2, 60, 90)
    assert [e["start"] for e in events.table_events(boxes, set(), POLY)] == [0, 60]


def test_staff_already_there_means_no_wait():
    [e] = events.table_events(person(1, 10, 60) + person(9, 0, 30), {9}, POLY)
    assert e["wait_s"] == 0


def test_staff_visit_before_guests_does_not_count():
    [e] = events.table_events(person(1, 10, 60) + person(9, 0, 8), {9}, POLY)
    assert e["wait_s"] is None


def test_counter_ignores_staff_and_short_stops():
    boxes = person(1, 0, 20) + person(2, 0, 2) + person(9, 0, 50)
    [e] = events.counter_events(boxes, {9}, POLY)
    assert (e["person"], e["stay_s"]) == (1, 20)


@pytest.mark.parametrize("first,then,kind", [(0.25, 0.8, "entry"), (0.8, 0.25, "exit")])
def test_door_direction(first, then, kind):
    [e] = events.door_events(person(1, 0, 3, x=first) + person(1, 3.2, 8, x=then), set(), POLY)
    assert e["type"] == kind


def test_pacing_in_front_of_a_door_is_not_a_visit():
    boxes = person(1, 0, 5, x=0.8) + person(1, 5.2, 8, x=0.25) + person(1, 8.2, 14, x=0.8) + person(2, 0, 20, x=0.9)
    assert events.door_events(boxes, set(), POLY) == []


@pytest.mark.parametrize("start,expected", [(5, ["entry"]), (0, [])])
def test_new_track_just_inside_the_doorstep_is_an_entry_unless_the_video_starts_there(start, expected):
    door = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.75], [0.2, 0.75]]  # people stand at 0.77
    boxes = person(1, start, 9) + person(1, 9.2, 15, x=0.8) + person(2, 0, 30, x=0.9)
    assert [e["type"] for e in events.door_events(boxes, set(), door)] == expected


def test_door_ignores_people_who_never_leave_the_area():
    assert events.door_events(person(1, 0, 9), set(), POLY) == []


def test_people_count_peak_and_empty():
    boxes = person(1, 0, 10) + person(2, 5, 15)
    c = events.people_count(boxes, {1, 2}, 0, 20)
    assert (c["peak"], c["tracks"]) == (2, 2) and 5 <= c["peak_t"] <= 10
    assert events.people_count([], set(), 0, 10)["peak"] == 0


def test_staff_match_by_clothing_and_manual_choice_wins():
    h = {1: clothes(pink=1), 2: clothes(pink=0.5, black=0.5), 3: clothes(green=1)}
    assert events.staff_ids(h, [1], {}) == {1, 2}
    assert events.staff_ids(h, [1], {2: "customer", 3: "staff"}) == {1, 3}
    assert events.staff_ids(h, [], {}) == set()


def test_two_people_in_dark_clothes_are_not_both_staff():
    h = {1: clothes(skin=0.3, black=0.3, grey=0.4), 2: clothes(skin=0.2, black=0.5, grey=0.3)}
    assert events.staff_ids(h, [1], {}) == {1}


def test_staff_who_leave_as_guests_sit_down_did_not_serve():
    [e] = events.table_events(person(1, 10, 60) + person(9, 0, 10.2), {9}, POLY)
    assert e["wait_s"] is None


def test_in_and_out_by_the_same_door_is_one_entry_and_one_exit():
    boxes = person(1, 0, 3) + person(1, 3.2, 30, x=0.8) + person(1, 30.2, 33)
    assert [e["type"] for e in events.door_events(boxes, set(), POLY)] == ["entry", "exit"]


def test_average_includes_the_empty_time():
    assert events.people_count(person(1, 0, 30) + person(2, 0, 30), {1, 2}, 0, 60)["average"] == 1.0


def test_a_person_the_tracker_lost_for_a_moment_is_joined():
    pink, green = clothes(pink=1), clothes(green=1)
    boxes = person(1, 0, 10) + person(2, 11, 20) + person(3, 20.6, 30)
    assert events.join_tracks(boxes, {1: pink, 2: pink, 3: pink}) == {1: 1, 2: 1, 3: 1}
    assert events.join_tracks(boxes, {1: pink, 2: green, 3: green}) == {1: 1, 2: 2, 3: 2}


def test_people_far_apart_or_there_together_are_not_joined():
    pink = clothes(pink=1)
    boxes = person(1, 0, 10) + person(2, 11, 20, x=0.9) + person(3, 5, 20)
    assert events.join_tracks(boxes, {1: pink, 2: pink, 3: pink}) == {1: 1, 2: 2, 3: 3}


def test_entry_counts_even_if_the_person_later_ends_in_a_doorway():
    boxes = person(1, 0, 1) + person(1, 1.2, 20, x=0.8) + person(1, 20.2, 21)
    assert [e["type"] for e in events.door_events(boxes, set(), POLY)] == ["entry", "exit"]


def test_a_second_box_on_the_same_body_is_dropped():
    whole = person(1, 0, 10)
    upper = [(t, 2, x1 + 0.01, y1, x2, y2 - 0.15) for t, _, x1, y1, x2, y2 in whole[10:40]]
    behind = [(t, 3, x1 + 0.02, y1 - 0.08, x2 + 0.02, y2 - 0.1) for t, _, x1, y1, x2, y2 in whole]
    assert {b[1] for b in events.one_box_each(whole + upper + behind)} == {1, 3}


def test_a_staff_track_that_starts_on_a_guest_is_split():
    boxes = person(5, 0, 30) + person(6, 0, 30, x=0.8)
    looks = {5: {s: BLUE if s < 12 else RED for s in range(31)}, 6: {s: RED for s in range(31)}}
    out = events.split_staff(boxes, looks, {5, 6}, [RED])
    assert {b[1] for b in out if b[0] < 12} == {7, 6} and {b[1] for b in out if b[0] >= 12} == {5, 6}
    looks[5] = {s: BLUE if s < 3 else RED for s in range(31)}  # too short: somebody else can hide the staff
    assert events.split_staff(boxes, looks, {5, 6}, [RED]) == boxes
