# Decisions

Each entry says what I chose, why, and what it costs.

## The AI never counts

Language models miscount people in video. In TableWatch, code does the counting and timing, and the AI only picks a tool and words the answer.
Every number in an answer is checked against the tool results, with its unit. "25 minutes" fails if the tool said "25 seconds".
A failed answer gets one retry. After that the app says "I can't tell from this video."

Cost: some correct answers are refused, for example when the AI adds two numbers itself.

## Table times follow the table

A tracker loses people when someone walks in front of them, and then gives them a new number.
So a stay at a table means "a customer is in this area", with gaps of up to 6 seconds allowed. A lost number does not split the stay.

Cost: if one group leaves and another sits down within 6 seconds, they count as one stay.

## Staff are matched by strong clothing colours

The user clicks one staff member, and the app finds the same person again after the tracker loses them.
My first version compared all colours. It marked a guest in a black jacket as staff, because black, grey, skin and wood appear in almost every close-up.
Now only strong colours count. In the coffee clip, tracks of the server score 0.35 or more and everyone else scores 0.26 or less.

Cost: in a plain black uniform, staff are not found again automatically. The user has to click each one.

## Every face is blurred before a picture leaves the server

Questions such as "who has the longest hair?" need a vision model, so close-ups go to Groq.
A pose model finds the face of every person in the close-up. If it is not sure, the whole top of that person is blurred.

Cost: a hat or hairstyle is sometimes hidden, and the answer gets worse. The video on the page itself is not blurred.

## YOLO26 medium at 1280 pixels, 5 frames a second

I started with the nano model because it was fast on a laptop. It failed two of the pass marks: it found only half of the people in the crowded MOT17 videos.
The small model passed one of them and missed the other by a hair. On 24 test frames, medium had about a fifth less counting error than small.

Cost: 1.9 s for each frame on a laptop without a graphics card, against 0.7 s for small. Set `YOLO_MODEL=yolo26n.pt` for quick local work.
People in a cafe move slowly, so 5 frames a second is enough for waiting times. MOT17 shows that it loses people more often than 30 does.

## Footage from a research dataset

The long clips come from MEVA, which is recorded for research with a fixed security camera and has a CC BY 4.0 licence.
Its official labels say who enters, leaves and buys, so the event rules can be scored against someone else's work.

## AGPL-3.0

Ultralytics YOLO has this licence, so this project needs it too. A closed product would need a paid Ultralytics licence.
