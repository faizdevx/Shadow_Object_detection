<p align="center">
  <img src="docs/logo.png" width="128" alt="Shadow Watch logo">
</p>

<h1 align="center">Shadow Watch</h1>

<p align="center"><b>Find hidden people and objects from their shadows.</b><br>
Android app · on-device model · <a href="https://github.com/faizdevx/Shadow_Object_detection/releases/latest">download the APK</a> · <a href="https://faizdevx.github.io/Shadow_Object_detection/walkthrough.html">how it was built, step by step</a></p>

A pedestrian behind a parked car is invisible, but their shadow often falls onto the visible road.
Shadow Watch finds **shadows whose caster is not in view**. On live video it flags a **shadow that moves while
nothing next to it moves**, which is the signature of someone out of sight.

> **Research project, not a safety device.** On real driving footage it did not warn about any of 68 hidden people
> ([results](#driving-test)). It is meant for a phone held still, close to the scene.

<p align="center">
  <img src="docs/live.jpg" width="190" alt="Live mode: camera view, shadows tinted blue, ground map in the corner with ms per frame">
  <img src="docs/quiet.jpg" width="190" alt="A photo that is too dark: the app says it can't trust these shadows">
  <img src="docs/live_int8.jpg" width="190" alt="Live mode running the smaller INT8 model">
  <img src="docs/stream.jpg" width="190" alt="Dialog to stream detections to a computer">
</p>
<p align="center"><sub>Live mode with the ground map · says so when shadows can't be trusted · smaller, rougher INT8 model · stream to a computer</sub></p>

<p align="center">
  <img src="docs/photo_caster_visible.jpg" width="190" alt="Umbrella and its shadow: every shadow has a visible caster">
  <img src="docs/photo_caster_hidden.jpg" width="190" alt="Same shadow with the umbrella cropped out: Shadow A has no visible caster">
  <img src="docs/photo_report.jpg" width="190" alt="Map and report for the hidden umbrella: caster out of view 63%, Other object 69%">
  <img src="docs/photo_start.jpg" width="190" alt="Photo mode start screen with a Choose photo button">
</p>
<p align="center"><sub>Umbrella in view · umbrella cropped out · its map and report: "Other object" 69% · start screen</sub></p>

<p align="center">
  <img src="docs/photo_person.jpg" width="190" alt="A girl painted out of a photo, her shadows marked and placed on the map">
  <img src="docs/photo_person_report.jpg" width="190" alt="Report for those shadows: Person 96% and 72%, but caster in view">
  <img src="docs/guide.jpg" width="190" alt="In-app guide: four steps to use the app and what the colours mean">
</p>
<p align="center"><sub>Girl painted out of the photo: the app reads her shadows as "Person", but wrongly says her caster is in view · the in-app guide</sub></p>

| Mode | What it does |
|------|--------------|
| **Live** | Back camera, real time. Shadows are tinted blue. When a shadow moves and no caster is in view, the pill turns coral and reads *"Hidden mover"*, with when it will cross your path if it is heading there. |
| **Photo** | Upload an image. You get every shadow region, the chance that its caster is cut off or covered, and what the caster probably is (person, vehicle, bike/motorbike, animal, pole/sign, other object; also car, bicycle or bird when it is sure), from a second model that reads the shadow alone. |
| **Guide** | Opens on first launch: how to use the app and what the colours, map and messages mean. |

## Top-down view: where and how tall

<p align="center">
  <img src="docs/topdown.jpg" width="240" alt="Top-down view of the umbrella shadow on the ground, a dashed ring where its hidden caster stands, and four sliders">
</p>

Both modes place cast shadows on a map of the ground around the camera, in metres. A dashed ring marks where a hidden
caster stands.

- **Distance** comes from the camera's lens, its height above the ground and its tilt (`Geo.locate`).
- **Height** comes from the sun: `height = shadow length × tan(sun elevation)`. The caster stands at the sun-side end
  of the shadow. `≥` means the shadow is covered or cut off, so the caster is at least that tall and stands there or
  further toward the sun. Anything over 4 m reads "too big to size" (buildings, walls, merged shadows).
- **Live** reads tilt and compass from the phone's sensors and computes the sun from the time and your approximate
  location. Tap the map to change the camera height (0.3 to 2.5 m; the default is 1.4 m).
- **Photo** has no tilt in the file, so camera height, tilt, sun height and shadow direction are sliders. Sun height and
  direction are filled in when the photo records its time, place and compass heading.

The location permission is optional and only used to compute the sun's position, on the phone.

How well it measures: on synthetic data in `LogicTest`, a 1.7 m caster comes back within 0.3 m and its foot within
0.35 m. **It has not been checked against measured objects in the real world.**

## Photo checks (1.7)

**Were these shadows made by one sun?** Tap a shadow's tip, then the point of the object that casts it, for 3 or more
shadows. With one sun, every such line passes through the sun's spot in the picture (Kee, O'Brien and Farid, 2013).
The app finds the spot that fits best and tests each line's miss against tap error (chi-squared, 99%, tap error
assumed 2% of the photo's long side). With 4 or more lines it names the one whose removal lets the rest meet.

- Simulated scenes (`java CheckBench`, 3,000 per row, taps off by 10 px in a 1000 px photo): real photos flagged 0.8%,
  photos with one shadow turned 30-120° flagged 16.6%. So it catches few edits; when it flags, take it seriously.
- 69 real DESOBA photos with 4-6 shadows, points picked automatically (farthest shadow pixel, top of object): 20%
  flagged. Those points are rougher than careful taps, so this is a worst case. **No careful taps on real photos yet.**
- A fit proves nothing: a careful edit, or two shadows from the same edit, still fits.
- Tried first and dropped: doing it automatically from the 64 x 64 shadow map. On 600 DESOBA photos with one shadow
  turned 15°, real photos were flagged 35% of the time and edited ones 39%: no better than chance. Even with the true
  object outlines it was 19% against 62%.

**Time from shadows.** If a shadow looks like a person's (≥ 50%) and is fully in the photo, its length on the ground
gives the sun's height for someone 1.7 m tall. With the photo's date (or today) and place (or yours), the app lists
the times the sun is that high, and compares them with the photo's own time. It rests on the camera sliders, flat
ground and the 1.7 m guess. Checked only on synthetic data in `LogicTest`, not on real photos.

## Sky tab (1.8)

A sun and moon tracker, all worked out on the phone with no internet:

- **Camera:** the day's sun path (with the hour on it) and moon path drawn over the camera, from the phone's compass
  and tilt. An arrow at the edge points to the sun or moon when it's out of view.
- **Dial:** the same paths seen from above, north up, with lines to where they rise and set, and today's shadow of a
  1 m post.
- **Times:** sunrise, sunset, highest point, daylight, golden hour (sun between 4° below and 6° above the horizon),
  blue hour (6° to 4° below), first and last light, nautical and full darkness; moonrise, moonset, phase, share lit,
  next full and new moon. Any date, any time of day, and any place (type "lat, lon").
- **Shadow length:** type an object's height to get its shadow at the chosen time, or a shadow to get the height.

Accuracy: the moon uses Paul Schlyter's low-precision method plus parallax. Against PyEphem at 40 random times and
places, moon position was within 0.07° and the lit share within 0.3%. For Lucknow, 4 Dec 2026, sun times were within
1 minute and moon times within 5 minutes of PyEphem. `LogicTest` checks London's midsummer sunrise and sunset and the
January 2024 new and full moons. The camera view is only as good as the phone's compass.

## Live mode extras

- **Tracking.** Shadows are followed on the ground map in a compass-fixed frame, so turning the phone does not count as
  movement. Arrows show where each will be in one second. After a hidden-mover alert, the app estimates when it enters
  the 2 m wide path straight ahead. This is tested on simulated walkers only.
- **Staying quiet.** Alerts stop, with the reason shown, when the scene is too dark, the sun is down and the scene dim,
  the ground is full of glare, or shadows are too soft (cloud). Thresholds are set by hand. Wet roads are caught only
  when they glare, and headlight shadows are not recognised.
- **Speed.** The map shows milliseconds per frame. Long-press the status text to switch to the INT8 model.
- **Streaming.** Long-press the map to send tracks to a computer as JSON. [ros2/](ros2/README.md) turns them into ROS 2
  messages. Off by default; it is the only thing the internet permission is used for.

| Shadow model (`bench/quantize.py`) | Full | INT8 |
|---|---|---|
| Error, SBU / ViSha / CVSD (every 4th test image) | 4.4 / 6.9 / 18.0 | 4.8 / 8.5 / 19.6 |
| File size | 12.3 MB | 3.6 MB |
| One frame, PC, 1 thread | 11.5 ms | 9.3 ms |

Not timed on a real phone yet. The caster model stays full size: INT8 cut the earlier version from 65 % to 43 % right.

## Driving test

`bench/av2_bench.py` replays [Argoverse 2](https://www.argoverse.org/av2.html) driving footage through the app's own
code, with three front cameras merged onto one ground map (`app/tools/Replay.java`). It looks at 68 moments when a person
came out from behind a vehicle, plus 34 stretches where nobody did: 5.5 minutes in all.

| Alert | Warned before they appeared | False alarms |
|---|---|---|
| Pixel change (in the app) | **0 of 68** | 3 of 3 alerts (0.5 per minute) |
| Ground tracking (tried, not in the app) | **0 of 68** | 21 of 21 alerts (3.8 per minute) |

Why (`bench/why.py`):
- **Too far away.** Hidden people were typically 23 m off, where a shadow is a few cells of the 64×64 grid. Some shadow was
  found within 2 m of 33 of them, against 29 at the mirror-image spot where nobody was. That is close to chance.
- **The camera moves.** The pixel-change test needs a still camera. On a car everything changes.
- **Outlines flicker**, and on the ground map flicker looks like movement. That sank the tracking alert.

"Hidden" is worked out from labelled 3D boxes, not from a person checking each image, and not every scene is sunny. The
next step is a sharper shadow model trained on driving footage. Moving-camera alerts come after that.

**Drone views** were tried with VisDrone. From above, the shadow model mistook trees and dark roofs for shadows, so the
labels were unusable and no overhead model was trained.

## How it works

```
camera frame ─► MobileNetV3 + FPN (ONNX, on-device) ─► 4 maps at 64×64
                                                        0 shadow
                                                        1 cast shadow (vs attached)
                                                        2 caster object
                                                        3 caster out of frame (cut off or covered)
           └─► grey 64×64, diffed with the previous frame
ShadowLogic: shadow blobs → for each blob
    moveIn   = share of blob cells that changed since the last frame
    moveOut  = share of the ring (non-shadow cells next to it) that changed
    Live:  hidden mover ⇔ cast > 0.4, moveIn > 15 %, moveOut < 6 %   (3 of the last 5 frames)
    Photo: hidden = mean of map 3 over the blob
```

**Photo: learned caster matching.** The model learns directly whether a shadow's caster is in the frame. The
Cast & Attached dataset marks every cast shadow and the object casting it. During training, half of those images are
cropped so that a shadow stays while its caster is cut away, and some get the caster covered by a patch copied from
elsewhere in the photo (the pedestrian-behind-a-car case). Those shadows are labelled "caster out of frame". A caster
counts as visible when its part touching the shadow is visible, so a tree cut off at the top still owns its shadow.

**Photo: what cast it.** A second small model of its own (EfficientNet-B0, 4 M params, `train/exact.py`) looks at a
crop around one shadow plus its mask and names the caster. No dataset labels shadows by caster, so the labels are
built: `train/pseudo.py` runs a COCO Mask R-CNN over the ~11k training photos on the PC (training time only, never
shipped). Every shadow touching exactly one kind of detected object gets that class, and is stored twice: as
photographed, and with the object painted out. That gives 17,764 real samples. `train/desoba.py` does the same for
DESOBAv2, whose hand-sized object + shadow pairs need only a name: 24,320 shadows, names about 91 % right when checked by
hand. 15 % of each batch is synthetic shadows cast from 100k COCO object outlines. The model has 13 exact names and sums
them into the 6 broad ones.

**Live: motion.** A visible walker changes pixels next to the shadow too, and camera shake changes everything. Only a
shadow whose caster is out of view changes on its own. A parked car next to the shadow doesn't stop the alert: the car
is still, while the shadow moves.

## Results

Held-out test splits (`python train/evaluate.py`; 256×256 input, 64×64 output, 3.1 M params):

| Shadow detection | BER ↓ |
|---|---|
| SBU test | 4.40 |
| ViSha test | 6.94 |
| CVSD test | 18.07 |

**Is the caster in view?** The test uses 2,398 cast shadows from unseen Cast & Attached test images, cropped and
covered the same way as in training. 324 of them have their caster cut off or covered.

| Method | Hidden casters caught | False alarms |
|---|---|---|
| Old rule: "anything object-like within 3 cells?" | 49 % | 2 % |
| Learned map 3, cut-off 0.80 | 62 % | 2 % |
| Learned map 3, cut-off 0.75 (used in the app) | 68 % | 3 % |

**What cast it?** 141 real shadows from unseen Cast & Attached test photos, labelled by hand (not by the detector):

| Input | Right first guess | Right within two guesses |
|---|---|---|
| Caster still in the photo | 87 % (1.5: 83 %) | 96 % (1.5: 90 %) |
| Caster painted out (the hidden case) | 82 % (1.5: 73 %) | 93 % (1.5: 89 %) |

Per class (caster painted out): vehicle 97 %, animal 96 %, other object 83 %, bike 80 % (5 samples), person 62 % (was 71 %,
24 samples), pole/sign 0 % (4 samples).

A second test: 730 shadows from DESOBAv2 photos kept out of training, names checked by hand
(`bench/caster_desoba_labels.json`). Only the first guess counts:

| Input | 1.5 | 1.6 |
|---|---|---|
| Caster still in the photo | 77 % | 93 % |
| Caster painted out along its outline | 68 % | 88 % |
| A plain box around the caster painted out | 57 % | 79 % |

The box row is the fairest: painting out along the outline leaves a faint blur shaped like the object. These photos
come from the same collection as part of the training photos, so expect less on your own photos.

Exact names are shown only for car (right 84-85 % of the times it is shown), bicycle (96-100 %) and bird (89-100 %, only
9-12 cases); the limits were set on separate photos, but which names to keep was decided on this test. Truck / bus,
motorbike, dog and ball were right less than 75 % of the time in at least one test, so they keep their broad name.

## Datasets

| Priority | Dataset | Used for |
|---|---|---|
| 1 | [ViSha](https://erasernut.github.io/ViSha.html) (120 videos) | moving shadows, every 4th frame |
| 2 | [CVSD](https://hizuka590.github.io/CVSD) (196 clips) | complex shadows, every 8th frame |
| 3 | [Cast & Attached](https://shilin21.github.io/attached_detection/) (1,166 train images) | cast-vs-attached, caster object, caster out of frame |
| 4 | [SBU](https://www3.cs.stonybrook.edu/~minhhoai/projects/shadow.html) (4k images) | generalisation |
| – | [DESOBAv2](https://github.com/bcmi/Object-Shadow-Generation-Dataset-DESOBAv2) (28,573 object + shadow pairs) | what cast it |
| – | [COCO 2017](https://cocodataset.org) annotations | object outlines for synthetic shadows; detector labels for real ones |

Cast & Attached masks leave scene shadows unlabelled, so those images only train maps 1–3. The other datasets only
train map 0. Validation uses the datasets' own held-out test clips (SBU-Test, ViSha test, CVSD test).

Download them into `data/sbu`, `data/visha`, `data/cvsd`, `data/castattached` (any depth; `train/train.py` globs for them).

## Build

```powershell
pip install torch timm opencv-python onnx
python train/train.py --epochs 25          # ~30 min on an RTX 3050, writes app/assets/shadow.onnx
python train/caster.py prep                # COCO outlines (needs data/coco/annotations)
python train/pseudo.py                     # ~80 min: real shadows labelled by what touches them
python train/desoba.py                     # ~90 min: needs data/desobav2/DESOBAv2_512.zip
python train/exact.py train                # ~25 min, writes app/assets/caster.onnx; "test" runs both tests
# data on a HDD? set SHADOW_CACHE to a folder on an SSD first
powershell -ExecutionPolicy Bypass -File app/build.ps1   # writes app/ShadowWatch.apk
adb install -r app/ShadowWatch.apk
python bench/quantize.py                   # INT8 shadow model and comparison
python bench/av2_bench.py meta             # then: events, frames (~3 GB), run, score
javac -cp app/build/sim -d app/build/sim app/tools/CheckBench.java; java -cp app/build/sim CheckBench   # one-sun check, simulated
```

`build.ps1` needs no Gradle, only Android SDK build-tools 34, platform 34 and JDK 17. It downloads the ONNX
Runtime AAR, runs `app/tools/LogicTest.java`, then signs with a key it creates in `app/keys/`.
Keep that key, because updates must be signed with it. Use `-Emulator` to also pack x86_64 libs.

## The desk test

1. Put a desk lamp low and to one side, then a book standing upright, with a small toy behind it.
2. Aim the phone so it sees the shadow on the desk but **not** the toy, which is hidden by the book.
3. Slide the toy slowly. Its shadow moves while nothing visible moves, and the pill turns coral: *Hidden mover*.
4. Move the toy into view and keep sliding it. The pixels next to the shadow now change with it, so the pill goes back to *casters in view*.

A desk lamp is not the sun, so ignore the map's heights in this test.

## Limits

- Not for use from a moving vehicle: see the driving test.
- The map assumes flat ground. A shadow on a wall or slope lands in the wrong place.
- Heights need real sunlight, with the sun at least 8° up, and a working compass. Indoors they mean nothing.
- Distances and heights scale with the camera height: set it wrong by 20% and both are 20% off.
- Photo mode still misses about a third of hidden casters. One example: a dress-stand shadow on a wall, cropped so
  only a few hooks of the stand remain, scores just below the cut-off.
- The report screenshots above are from 1.3. With the 1.6 model the cropped umbrella still reads wrong, "Vehicle" (39 %,
  "Other object" 30 %), but below 50 % the app says it is not sure.
- The caster-type guess is right about four times in five when the caster is hidden. Pole/sign almost never works. Most
  training labels come from a detector, so its mistakes are in there too.
- The motion check assumes the phone is roughly still. Hand-held use works because whole-frame motion suppresses alerts, but it also hides real ones.
- The 64×64 output grid misses very small shadows (under ~0.3 % of the frame).
