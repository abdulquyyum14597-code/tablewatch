# Project context

Start here in a new session. Rules and commands are in `CLAUDE.md`, reasons for each choice in `DECISIONS.md`, all scores in `backend/evals/RESULTS.md`.

## What it is

You ask a cafe's camera video a question in plain English. The answer comes with the moment and outlines that prove it.
It is a portfolio project for computer vision jobs on Upwork. The owner is not a programmer, so explain things in plain words.

- Site: https://tablewatch-nine.vercel.app (Vercel builds it again after each push)
- API: https://abdulquyyum14597--tablewatch-api-api.us-east.modal.run (Modal, manual deploy)

## Where things are

| File | Job |
|---|---|
| `backend/app/analyze.py` | Video to tracks: YOLO26, BoT-SORT, 5 frames a second. Saves to `data/<id>/events.db` |
| `backend/app/events.py` | Tracks to events: door visits, table waits, counter stays, staff matching |
| `backend/app/tools.py` | The tools that the AI can call, and face blur |
| `backend/app/agent.py` | The Groq loop, backup model, number check, saved answers |
| `backend/app/numbers.py` | Finds numbers in an answer and compares them with tool results |
| `backend/app/main.py`, `store.py` | API, upload limits, files and SQLite |
| `backend/app/samples.py` | Puts the areas, staff and suggested questions from `evals/sample_setup.json` into the four samples. Clears saved answers |
| `backend/modal_app.py` | Live server: web container, upload job, hourly clean-up |
| `backend/evals/` | Benchmarks, labels, pass marks (`gates.json`) and `error_notes.md` |
| `frontend/src/components/` | `App`, `Player`, `Timeline`, `Chat` |

## Update the live site

From `backend/`, with `PYTHONUTF8=1` (Modal's output fails without it on Windows):

1. Server code: `FRONTEND_URL=https://tablewatch-nine.vercel.app uvx modal deploy modal_app.py`
2. A sample: `MSYS_NO_PATHCONV=1 uvx modal volume put -f tablewatch-data data/<id> /<id>`. The site shows it after the server sleeps, or after the next upload.

## Things that cost time before

- Groq's free plan gives 100 requests a day for each model, and one comes back every 14 minutes. A question needs 2 or more.
- A change in `agent.py`, `numbers.py`, `tools.py` or `events.py` makes the saved benchmark answers invalid.
- A change in `analyze.py` or `tracker.yaml` means about 45 minutes of processing for each coffee clip on this laptop.
- `coffee-1105` was the held-out clip. It was scored once on 2026-12-23. Do not tune on it. A new fair test needs a new clip.
- Uploads run on processors: Modal wants a payment card for a graphics card.

## Status on 2026-12-23

Finished and live with four samples. All video pass marks are met, also on the held-out clip. The reviewer and tester agents each did two rounds.
The owner asked to shorten the AI benchmark: 32 of 43 questions were asked and 30 were right. They will send feedback next.

Known problems, not fixed:

- q22: the backup model missed a red hat, because only the 12 people closest to the camera are checked.
- q31: the backup model did not use the object tool for "how many dogs".
- Bags are often missed. In crowds the count is about 1 person too low.
- On a phone, people are small targets when you mark staff. Number labels can cover people.
- Keyboard focus goes back to the top after "Mark areas" and "Save".
- Your uploads leave the video list after a reload, but their address still works.
- Overlapping door areas can count one person twice.
- The number check proves that a number came from a tool. It cannot prove that the sentence describes it correctly.

Ideas for later: live camera feed (the job posts ask for it), a graphics card for uploads, the 11 questions about the held-out clip.
To finish those, set `GROQ_API_KEY` and run `python -m evals.run_evals --final`. It asks all 43 with the main model and needs about a day.
