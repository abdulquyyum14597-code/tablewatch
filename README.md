# TableWatch

Ask a cafe's security video a question in plain English, and get an answer with proof.

**[Try it live](https://tablewatch-nine.vercel.app)** (the first page load can take about 20 seconds, because the server sleeps when nobody uses it)

![Three questions about two cafe videos. Each answer jumps to the moment that proves it and outlines the people.](docs/demo.gif)

Small cafes and restaurants often have cameras that nobody watches. TableWatch turns the video into times and counts, so the owner can ask:

| Question | What comes back |
|---|---|
| How long did the customer wait for staff? | The time, and a jump to the moment when staff arrived |
| How many people came in through the doors? | The count, with each visit on a timeline |
| How long did people wait at the counter? | The average and the longest stay, with that person outlined |
| Who has the longest hair? | The person outlined, marked as an AI judgement |

## How it works

```mermaid
flowchart LR
    V[Video] --> Y["YOLO26 + BoT-SORT<br/>find and follow people"]
    Y --> D[("SQLite<br/>one per video")]
    Z["You mark tables, doors<br/>and one staff member"] --> E["Event rules<br/>sat down, served, came in"]
    D --> E
    Q[Your question] --> A["AI agent<br/>picks a tool"]
    A <--> E
    A <-->|"appearance questions"| P["Close-ups with<br/>blurred faces"]
    A --> C{"Is every number<br/>in a tool result?"}
    C -->|yes| R["Answer, moment<br/>and outlines"]
    C -->|"no, after one retry"| N["I can't tell<br/>from this video"]
```

Language models are bad at counting people in video, so here the AI never counts. Python measures, and the AI picks the tool and words the answer. Each number in an answer is checked against the tool results together with its unit, so "25 minutes" fails when the tool said "25 seconds".

[DECISIONS.md](DECISIONS.md) explains each larger choice and what it costs.

## How accurate it is

The pass marks were fixed before the first score, in [gates.json](backend/evals/gates.json). [RESULTS.md](backend/evals/RESULTS.md) has every number, including the failures.

Tracking is scored with the official TrackEval code on MOT17, a standard benchmark of crowded street video. Doors and purchases are scored against the official labels of the MEVA dataset, which somebody else made.

| What was measured | Data | Score | Pass mark |
|---|---|---|---|
| Following people (HOTA, 0 to 100) | MOT17, 3 fixed-camera videos at 5 frames a second | 48.9 | 34.0 |
| Counting people in a picture | MOT17, 363 pictures | 15% average error | 19% |
| Counting people in a picture | Coffee clips, 30 pictures counted by hand | 7% average error | 19% |
| Door visits (F1, 0 to 1) | MEVA labels, 22 visits in 2 clips | 0.85 | 0.70 |
| Purchases seen at the counter | MEVA labels, 12 purchases in 2 clips | 12 of 12 | 80% |
| Door visits, clip kept aside | MEVA labels, 12 visits | 0.92 | 0.70 |
| Purchases, clip kept aside | MEVA labels, 3 purchases | 3 of 3 | 80% |

The door rules were adjusted on the first two coffee clips, so those two rows are optimistic. The third clip was kept aside and scored once, after the code was final.

The answers were tested with 32 of the 43 prepared questions. TableWatch got 30 right: 15 of 15 with the main language model and 15 of 17 with the smaller backup model. A count may be off by one or two people and still pass. A vision model that only gets still frames from the same videos was also asked 21 of these questions. It got 8 right, and TableWatch got 20 of the same 21. The other 11 questions, all about the third clip, were not asked because of the free daily limit of the AI service. The pass mark was set for all 43, so it is not claimed here.

## Limits

- Wait times need a fixed camera, and you have to mark the tables and one staff member first.
- Staff are recognised by strong clothing colours. In a plain black uniform, click each staff member.
- If the tracker loses someone who stands close to a door, that can count as a visit.
- Object counts are estimates. Bags are often missed.
- Appearance answers come from a vision model that sees blurred close-ups of at most 12 people.
- It works on recorded clips. There is no live camera feed yet.

## Privacy

There is no face recognition, and nobody is followed from one video to another. Only close-ups with blurred faces go to the AI service. No automatic check proves that every face is covered in every video. Uploads get a random address and are deleted after 24 hours.

## Run it on your computer

You need Python 3.12, Node 22 and a free [Groq key](https://console.groq.com/keys).

```bash
git clone https://github.com/abdulquyyum14597-code/tablewatch
cd tablewatch/backend
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Linux and Mac: .venv/bin/python
cp ../.env.example .env                                       # then add your key
.venv/Scripts/python -m uvicorn app.main:app --port 8000
```

In a second terminal:

```bash
cd tablewatch/frontend
npm install
npm run dev
```

Open http://localhost:3000 and upload a clip of up to 60 seconds. Without a graphics card, a laptop needs about 12 minutes for a full minute of video. The live server needs about 3.

The tests need no key and no graphics card: `python -m pytest -q` from `backend/`. The benchmarks run with `python -m evals.run_evals`.

## Built with

Python, FastAPI, Ultralytics YOLO26, OpenCV, SQLite, Groq, Next.js and Tailwind. The website runs on Vercel and the video server on Modal.

## Footage and licence

The coffee stand clips come from the [MEVA dataset](https://mevadata.org) by Kitware Inc. and IARPA (CC BY 4.0). The table clip is from [Pexels](https://www.pexels.com/video/a-man-checking-his-laptop-while-giving-his-orders-to-the-waitress-6327634/). Details are in [SOURCES.md](backend/evals/labels/SOURCES.md).

The code is AGPL-3.0, because Ultralytics YOLO is.
