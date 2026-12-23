# TableWatch

Ask questions about a cafe's security video. `backend/` is Python 3.12 (FastAPI, YOLO26, Groq). `frontend/` is Next.js.

Current state, file map and known problems: @CONTEXT.md. Update it when one of these changes.

## Commands

Run backend commands from `backend/`. The virtual environment is `backend/.venv`.

- Tests: `.venv/Scripts/python -m pytest -q` (one file: add `tests/test_events.py`)
- Lint: `.venv/Scripts/python -m ruff check . && .venv/Scripts/python -m ruff format --check .`
- API: `.venv/Scripts/python -m uvicorn app.main:app --port 8000`
- Process a sample: `.venv/Scripts/python -m app.analyze <id> <file> <name> <credit>`
- Benchmarks: `.venv/Scripts/python -m evals.run_evals` (writes `evals/RESULTS.md`)
- Frontend, from `frontend/`: `npm run dev`, `npm run lint`, `npm run build`

## Rules that the code cannot show

- **The AI never counts.** Python measures. The AI picks a tool and explains. Do not weaken `unsupported_numbers`.
- **Privacy.** No face recognition. Only `contact_sheet` pictures, with faces blurred, may leave the server.
- Uploads have random ids and are deleted after 24 hours. Samples are read-only.
- Never commit videos, weights or `.env`. Sources and licences are in `backend/evals/labels/SOURCES.md`.
- C: is nearly full on this laptop. Put caches and temporary files on D:.
- The laptop has 2 cores and no GPU. Do not run two video jobs at once.

## Git

- Commit and push after every small working step, so that any step can be undone.
- Run the tests before each push.

## Definition of done

A change is not finished because it looks right. For a feature or a fix to analysis, events, tools or the agent:

1. Tests and lint pass.
2. Start three agents from `.claude/agents/`: `reviewer`, `tester` and `benchmarker`. They work separately and have not seen how the code was written.
3. Check each finding against the code yourself. Fix the real ones. Say why you rejected the others.
4. Run at most two rounds. Then list what is still open.
5. Every gate in `backend/evals/gates.json` passes. **Never lower a gate to make it pass.** If a gate cannot be met, publish the real number and say so.
6. Report the command and its output, not "all good".

For text or style changes, step 1 is enough.

## Writing style

Simplified technical English. One idea per sentence. Short, common words. Active voice. Define a technical term at first use.
Use a diagram when it is faster than text. After each benchmark run, update `evals/RESULTS.md` and, for a choice, `DECISIONS.md`.
