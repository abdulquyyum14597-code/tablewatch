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
Now only strong colours count, averaged over the whole time someone is in view. An earlier version used the first 8 seconds, when people are often half hidden, and it marked at least nine guests as staff.
In both tuning clips, clear views of the server now score 0.71 or more and every guest scores 0.32 or less. The limit is 0.5.

Cost: a few short or half-hidden glimpses of the server still count as a guest. In a plain black uniform, staff are not found again automatically, so the user has to click each one.

## Every face is blurred before a picture leaves the server

Questions such as "who has the longest hair?" need a vision model, so close-ups go to Groq.
A pose model looks for faces in a wider picture around the person, because a neighbour cut off by the edge is hard to recognise.
Each person in the close-up needs a clear face of their own. Without one, the top 40% of that person is blurred. I looked at 96 close-ups from the crowded clips and saw no uncovered face, but no automatic check proves this for every video.

Cost: in a crowd, hats, hair and clothes are often hidden, and the answer gets worse. The video on the page itself is not blurred.

## YOLO26 medium at 1280 pixels, 5 frames a second

I started with the nano model because it was fast on a laptop. It failed two of the pass marks: it found only half of the people in the crowded MOT17 videos.
The small model passed one of them and missed the other by a hair. On 24 test frames, medium had about a fifth less counting error than small.

Cost: 1.9 s for each frame on a laptop without a graphics card, against 0.7 s for small. Set `YOLO_MODEL=yolo26n.pt` for quick local work.
People in a cafe move slowly, so 5 frames a second is enough for waiting times. MOT17 shows that it loses people more often than 30 does.

## A door visit is where a track starts or ends

The doors in the coffee clips are made of glass, so people are visible before they come in, and the tracker often gives them a new number on the doorstep.
Someone came in if their track starts at the door and moves into the room, and went out if it ends at the door. The first rule counted each crossing, so a man who paced near a door was counted several times.

Cost: if the tracker loses someone who is standing close to a door, that counts as a visit.

## One box for each body

YOLO26 sometimes outlines a whole person and their upper half as two people. A tester found it: the app said 21 people at a moment when 17 were in view.
The app now drops a box if it lies inside another one and both start at the same head. MOT17 scores stayed within 0.1 points.

Cost: a person directly behind another of the same height can be dropped. On the coffee clips the app now counts about one person too few on average.

## A staff track can start on a guest

The tracker can jump from a guest to a staff member who walks past, and then the guest looks like staff. This gave a false waiting time.
The app compares the clothes with the marked staff each second. If they clearly differ for 5 seconds, that part gets its own number.
I tried this for all people first. Half of the changes it found were one person walking into other light, so it is used for staff only.

Cost: it needs staff with a strong clothing colour. In dark uniforms the mistake can still happen.

## Common objects come from the main YOLO model

YOLOE can look for any word, but it found one bag where at least three were in view, and called an ornament a cup. The standard model did better on both.
It handles the 80 kinds of object it was trained on, and YOLOE handles the rest.

Cost: small or half-hidden things are still missed, mostly bags. The app calls each object count an estimate.

## Footage from a research dataset

The long clips come from MEVA, which is recorded for research with a fixed security camera and has a CC BY 4.0 licence.
Its official labels say who enters, leaves and buys, so the event rules can be scored against someone else's work.

## The live server has no graphics card

Uploads run on 8 processor cores at Modal. A graphics card there needs a payment card on the account.
A full 60-second clip of a busy room took under 3 minutes, which is acceptable for a demo.

Cost: one upload runs at a time, so a second visitor waits. For real use, add `gpu="T4"` to `video_job` in `modal_app.py`.

## A backup AI model for busy days

Groq's free plan allows 100 requests a day for each model. When the main model is used up, a smaller one from the same family takes over.
The number check is the same for both. The benchmark scores belong to the main model only.

Cost: the smaller model may choose a wrong tool more often. I have not measured how often.

## AGPL-3.0

Ultralytics YOLO has this licence, so this project needs it too. A closed product would need a paid Ultralytics licence.
