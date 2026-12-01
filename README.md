# Shadow Watch: hidden people from their shadows

A pedestrian behind a parked car is invisible, but their shadow often falls onto the visible road.
Shadow Watch finds **shadows with no object attached**. On live video it flags a **shadow that moves while
nothing next to it moves**, which is the signature of someone out of view.

It is an Android app with two modes:

| Mode | What it does |
|------|--------------|
| **Live** | Back camera, real time. Shadows are tinted blue. When a shadow moves and no caster is in view, the pill turns coral and reads *"Hidden mover"*. |
| **Photo** | Upload an image. You get every shadow region, the chance that its caster is out of view, and a ranked guess of what the caster may be (person, vehicle, small object/animal, pole/structure). |

## How it works

```
camera frame ─► MobileNetV3 + FPN (ONNX, on-device) ─► 3 maps at 64×64
                                                        0 shadow
                                                        1 cast shadow (vs attached)
                                                        2 caster object
           └─► grey 64×64, diffed with the previous frame
ShadowLogic: shadow blobs → for each blob
    caster   = strongest caster-object prob in a 3-cell ring around it
    moveIn   = share of blob cells that changed since the last frame
    moveOut  = share of the ring (non-shadow) that changed
    Live:  hidden mover ⇔ cast > 0.4, moveIn > 15 %, moveOut < 6 %   (3 of the last 5 frames)
    Photo: hidden = cast × (1 − caster)
```

`moveOut` is the key trick. A visible walker changes pixels next to the shadow too, and camera shake changes
everything. Only a shadow whose caster is out of view changes on its own. In Live mode the caster channel does not
veto the alert, because the parked car hiding the pedestrian sits right next to the shadow and would look like its
caster. The car is still, though, and the shadow moves.

## Datasets

| Priority | Dataset | Used for |
|---|---|---|
| 1 | [ViSha](https://erasernut.github.io/ViSha.html) (120 videos) | moving shadows, every 4th frame |
| 2 | [CVSD](https://hizuka590.github.io/CVSD) (196 clips) | complex shadows, every 8th frame |
| 3 | [Cast & Attached](https://shilin21.github.io/attached_detection/) (1,166 train images) | cast-vs-attached and caster-object channels |
| 4 | [SBU](https://www3.cs.stonybrook.edu/~minhhoai/projects/shadow.html) (4k images) | generalisation |

Cast & Attached masks leave scene shadows unlabelled, so those images only train channels 1–2. The other
datasets only train channel 0. Validation uses the datasets' own held-out test clips (SBU-Test, ViSha test, CVSD test).

Results on held-out test splits (`python train/evaluate.py`, 64×64 output, 256×256 input, 3.1 M params):

| | BER ↓ |
|---|---|
| SBU test | 4.49 |
| ViSha test | 6.98 |
| CVSD test | 18.22 |
| Cast/Attached test: cast-shadow IoU 0.59, caster-object IoU 0.73 | |

Download them into `data/sbu`, `data/visha`, `data/cvsd`, `data/castattached` (any depth; `train/train.py` globs for them).

## Build

```powershell
pip install torch timm opencv-python onnx
python train/train.py --epochs 25          # ~25 min on an RTX 3050, writes app/assets/shadow.onnx
# data on a HDD? set SHADOW_CACHE to a folder on an SSD first
powershell -ExecutionPolicy Bypass -File app/build.ps1   # writes app/ShadowWatch.apk
adb install -r app/ShadowWatch.apk
```

`build.ps1` needs no Gradle, only Android SDK build-tools 34, platform 34 and JDK 17. It downloads the ONNX
Runtime AAR, runs `app/tools/LogicTest.java`, then signs with a key it creates in `app/keys/`.
Keep that key, because updates must be signed with it. Use `-Emulator` to also pack x86_64 libs.

## The desk test

1. Put a desk lamp low and to one side, then a book standing upright, with a small toy behind it.
2. Aim the phone so it sees the shadow on the desk but **not** the toy, which is hidden by the book.
3. Slide the toy slowly. Its shadow moves while nothing visible moves, and the pill turns coral: *Hidden mover*.
4. Move the toy into view and keep sliding it. The pixels next to the shadow now change with it, so the pill goes back to *casters in view*.

## Limits

- In a single photo, a shadow thrown some distance from its caster (on a wall behind an object, for example)
  can read as "caster out of view", because the caster must sit within ~3 cells (5 % of the frame) of the shadow.
- The caster-type guess comes from the shadow's shape and size, so treat it as a hint. Low light stretches shadows.
- The motion check assumes the phone is roughly still. Hand-held use works because whole-frame motion suppresses alerts, but it also hides real ones.
- The 64×64 output grid misses very small shadows (under ~0.3 % of the frame).
