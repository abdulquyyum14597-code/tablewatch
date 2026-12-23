import time

import pytest
from fastapi.testclient import TestClient

from app import agent, main, store


@pytest.fixture
def api(monkeypatch):
    main._hits.clear()
    monkeypatch.setattr(main, "start_job", lambda vid: None)
    with TestClient(main.app) as c:
        yield c


def fake_video(monkeypatch, seconds):
    monkeypatch.setattr(main.analyze, "probe", lambda p: (seconds, 25, 640, 360))
    monkeypatch.setattr(main.analyze, "to_web_video", lambda a, b, s=None: b.write_bytes(b"x"))
    monkeypatch.setattr(main.analyze, "frame_at", lambda p, t: None)


MP4 = b"\0\0\0\x18ftypisom"


def send(api, data=MP4):
    return api.post("/api/videos", files={"file": ("my clip.mp4", data)})


def test_upload_is_private_and_limited(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_QUEUE", 9)
    fake_video(monkeypatch, 20)
    r = send(api)
    assert r.status_code == 201 and len(r.json()["id"]) >= 20
    assert r.json()["id"] not in [v["id"] for v in api.get("/api/videos").json()]
    send(api), send(api)
    assert send(api).status_code == 429


def test_upload_rejects_long_large_and_broken_files(api, monkeypatch):
    before = len(list(store.DATA.iterdir()))
    assert send(api, b"not a video").status_code == 415
    fake_video(monkeypatch, 90)
    assert send(api).status_code == 413
    assert send(api, b"#EXTM3U\nfile:///etc/passwd").status_code == 415
    monkeypatch.setattr(main, "MAX_BYTES", 2)
    assert send(api).status_code == 413
    assert len(list(store.DATA.iterdir())) == before  # nothing is left behind


def test_refused_files_do_not_use_up_the_limit(api, monkeypatch):
    fake_video(monkeypatch, 20)
    for _ in range(4):
        assert send(api, b"not a video").status_code == 415
    assert send(api).status_code == 201


def test_damaged_file_is_refused(api, monkeypatch):
    fake_video(monkeypatch, 20)

    def no_picture(p, t):
        raise ValueError

    monkeypatch.setattr(main.analyze, "frame_at", no_picture)
    assert send(api).status_code == 415


@pytest.mark.parametrize("name,x", [("  ", "0"), ("Table", "NaN"), ("Table", "1e300"), ("Table", "-500")])
def test_bad_areas_are_refused_and_the_video_still_opens(api, video, name, x):
    mine = video("mine", sample=False, created=time.time())
    body = f'{{"zones": [{{"name": "{name}", "kind": "table", "poly": [[{x}, 0], [1, 0], [1, 1]]}}]}}'
    r = api.put(f"/api/videos/{mine}/setup", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert api.get(f"/api/videos/{mine}").status_code == 200


def test_file_of_a_waiting_upload_is_409(api, video):
    mine = video("mine", sample=False, created=time.time())
    store.update_meta(mine, status="queued")
    assert api.get(f"/api/videos/{mine}/file").status_code == 409


@pytest.mark.parametrize("bad", ["..", "..%2f..%2fx", "a%00b", "nope"])
def test_bad_ids_are_404(api, bad):
    assert api.get(f"/api/videos/{bad}/file").status_code == 404


def test_expired_uploads_are_deleted_and_samples_stay(video):
    video("old", sample=False, created=time.time() - 25 * 3600)
    video("new", sample=False, created=time.time())
    video("sample", sample=True)
    gone = store.delete_expired()
    assert "old" in gone and "new" not in gone and "sample" not in gone
    assert not store.folder("old").exists() and store.folder("sample").exists()


def test_samples_are_read_only_and_setup_clears_answers(api, video):
    body = {"zones": [], "staff": []}
    assert api.put(f"/api/videos/{video('s1')}/setup", json=body).status_code == 403
    mine = video("mine", sample=False, created=time.time())
    store.cache_answer(mine, "q", {"answer": "old"})
    assert api.put(f"/api/videos/{mine}/setup", json=body).status_code == 200
    assert store.cached_answer(mine, "q") is None


def test_info_has_wait_time(api, video):
    r = api.get(f"/api/videos/{video()}").json()
    assert r["zones"][0]["events"][0]["wait_s"] == 25 and r["staff_ids"] == [2]


def test_cached_answers_work_without_a_key(api, video, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    vid = video("cached")
    assert api.post(f"/api/videos/{vid}/ask", json={"question": "New one?"}).status_code == 503
    store.cache_answer(vid, agent._key("Known one?"), {"answer": "Yes"})
    assert api.post(f"/api/videos/{vid}/ask", json={"question": "Known one?"}).json()["answer"] == "Yes"


def test_ai_limit_gives_a_clear_message(api, video, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")

    def limited(*a):
        raise agent.RateLimited

    monkeypatch.setattr(agent, "ask", limited)
    r = api.post(f"/api/videos/{video('lim')}/ask", json={"question": "Anything?"})
    assert r.status_code == 429 and "limit" in r.json()["detail"]


def test_large_body_is_refused_before_it_is_read(api):
    r = api.post("/api/videos", content=b"x", headers={"content-length": str(10**10)})
    assert r.status_code == 413
    assert api.post("/api/videos", content=iter([b"x"])).status_code == 411


def test_uploads_wait_their_turn(api, video, monkeypatch):
    fake_video(monkeypatch, 20)
    monkeypatch.setattr(main, "MAX_QUEUE", 1)
    vid = video("busy", sample=False, created=time.time(), status="working")
    assert send(api).status_code == 503
    store.update_meta(vid, status="ready")
    assert send(api).status_code == 201


def test_all_visitors_share_a_daily_limit(api, video, monkeypatch):
    fake_video(monkeypatch, 20)
    monkeypatch.setattr(main, "ALL_UPLOADS_PER_DAY", 1)
    video("sample")
    assert send(api).status_code == 201
    r = send(api)
    assert r.status_code == 503 and "today" in r.json()["detail"]


def test_job_failure_is_reported_and_leaves_no_raw_file(video):
    vid = video("broken", sample=False, created=time.time(), status="queued")
    (store.folder(vid) / "raw").write_bytes(b"junk")
    main.run_job(vid)
    assert store.load_meta(vid)["status"] == "failed" and not (store.folder(vid) / "raw").exists()


def test_a_job_that_died_is_marked_failed(api, video):
    vid = video("dead", sample=False, created=time.time() - 3600, status="working")
    assert api.get(f"/api/videos/{vid}").json()["status"] == "failed"


def test_expired_upload_is_gone_even_before_the_cleanup(api, video):
    vid = video("late", sample=False, created=time.time() - 25 * 3600)
    assert api.get(f"/api/videos/{vid}/file").status_code == 404 and not store.folder(vid).exists()


def test_ai_failure_gives_a_clear_message(api, video, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")

    def broken(*a):
        raise agent.Unavailable

    monkeypatch.setattr(agent, "ask", broken)
    assert api.post(f"/api/videos/{video('brk')}/ask", json={"question": "Anything?"}).status_code == 503
