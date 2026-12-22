# Test footage

## Short clips from Pexels

The [Pexels licence](https://www.pexels.com/license/) allows free use and editing.
It does not allow a clip to show identifiable people in a bad light, or to imply that they endorse a product.
The clips are not in Git. Download each one from its page at 1280x720 and save it as `backend/evals/clips/<id>.mp4`.

"Camera shift" is the largest movement of the picture, for a frame 640 pixels wide.

| Clip | Length | Camera shift | Used for |
|---|---|---|---|
| [6327634](https://www.pexels.com/video/a-man-checking-his-laptop-while-giving-his-orders-to-the-waitress-6327634/) | 24 s | 15 px | Table wait time, staff or customer |
| [17540559](https://www.pexels.com/video/westfield-shepherd-s-bush-hammersmith-london-17540559/) | 19 s | 7 px | Counting from above, small people |
| [38275426](https://www.pexels.com/video/vibrant-dining-scene-at-singapore-changi-airport-38275426/) | 8 s | 10 px | Crowded room, bags |
| [6828711](https://www.pexels.com/video/people-inside-a-cafe-6828711/) | 9 s | 23 px | Counter and table, appearance questions |

## Coffee stand from MEVA

Three clips of 5 minutes each, from one fixed security camera (G421) over a coffee counter with cafe tables and doors.
It is part of the [MEVA dataset](https://mevadata.org) by Kitware Inc. and IARPA, which says that about 100 actors perform its scenes.
Licence: CC BY 4.0. Changes made here: smaller size, new encoding, outlines added in the app.

| Sample | Source file | Save as | Used for |
|---|---|---|---|
| `coffee-1055` | [10-55-01 to 11-00-01](https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/11/2018-03-07.10-55-01.11-00-01.school.G421.r13.avi) | `g421_1055.avi` | Setting up areas and rules |
| `coffee-1100` | [11-00-01 to 11-05-01](https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/11/2018-03-07.11-00-01.11-05-01.school.G421.r13.avi) | `g421_1100.avi` | Setting up areas and rules |
| `coffee-1105` | [11-05-01 to 11-10-01](https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/11/2018-03-07.11-05-01.11-10-01.school.G421.r13.avi) | `g421_1105.avi` | Final score only |

The labels of who enters, leaves, buys and sits down come from the official
[MEVA annotations](https://gitlab.kitware.com/meva/meva-data-repo).
