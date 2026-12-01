"""Early-warning benchmark on Argoverse 2 (public, CC BY-NC-SA 4.0; data is downloaded, never redistributed).

Question: when a pedestrian or cyclist comes out from behind a vehicle, does the shadow alert fire before they become
visible, how many seconds earlier, and how often does it fire with nobody hidden?

  python bench/av2_bench.py meta      # annotations, calibration, poses for the 150 validation logs (~110 MB)
  python bench/av2_bench.py events    # emergence events + windows with nobody emerging -> bench/out/events.json
  python bench/av2_bench.py frames    # the three front cameras for those windows only
  python bench/av2_bench.py run       # shadow model + the app's own Java logic (app/tools/Replay.java) per window
  python bench/av2_bench.py score     # -> bench/out/av2_results.md

Visibility comes from the 3D boxes: an agent is hidden in a camera when nearer vehicle boxes cover >80% of its
projected box, visible when <50% is covered. Timestamps in AV2 are anonymised, so the sun's position is unknown:
the benchmark tests the motion alert (which needs no sun) and matches shadows to agents by ground distance.
"""
import json, os, random, re, subprocess, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd

ROOT, OUT = 'data/av2', 'bench/out'
BUCKET, SPLIT = 'https://argoverse.s3.amazonaws.com', 'datasets/av2/sensor/val/'
CAMS = ('ring_front_center', 'ring_front_left', 'ring_front_right')
AGENTS = {'PEDESTRIAN', 'BICYCLIST', 'WHEELCHAIR', 'STROLLER'}
VEHICLES = {'REGULAR_VEHICLE', 'LARGE_VEHICLE', 'BUS', 'BOX_TRUCK', 'TRUCK', 'TRUCK_CAB', 'VEHICULAR_TRAILER',
            'SCHOOL_BUS', 'ARTICULATED_BUS', 'MESSAGE_BOARD_TRAILER'}
HIDDEN_S, BEFORE_S, AFTER_S = 1.0, 4.0, 0.5   # hidden at least this long; window around the moment it appears
MATCH_M = 2.0                                   # a hidden-mover shadow this close to the agent counts as its alert
N, S = 64, 256                                  # model output grid and input size, as in the app


# ---------- download ----------
def ls(prefix):
    keys, token = [], None
    while True:
        q = f'{BUCKET}/?list-type=2&prefix={prefix}&delimiter=/' + (f'&continuation-token={urllib.parse.quote(token)}' if token else '')
        body = urllib.request.urlopen(q, timeout=60).read().decode()
        keys += re.findall(r'<(?:Key|Prefix)>([^<]*)</', body)
        m = re.search(r'<NextContinuationToken>([^<]*)<', body)
        if not m: return [k for k in keys if k != prefix]
        token = m.group(1)


def get(key, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0: return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    err = None
    for _ in range(3):
        try: urllib.request.urlretrieve(f'{BUCKET}/{key}', dest + '.part'); os.replace(dest + '.part', dest); return
        except Exception as e: err = e
    print('failed', key, err, flush=True)


def meta():
    names = [k.rstrip('/').split('/')[-1] for k in ls(SPLIT)]
    print(len(names), 'validation logs', flush=True)
    jobs = [(f'{SPLIT}{n}/{f}', f'{ROOT}/{n}/{f}') for n in names for f in
            ('annotations.feather', 'city_SE3_egovehicle.feather', 'calibration/egovehicle_SE3_sensor.feather', 'calibration/intrinsics.feather')]
    with ThreadPoolExecutor(16) as ex: list(ex.map(lambda j: get(*j), jobs))


# ---------- geometry ----------
def quat(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def cameras(log):
    ext = pd.read_feather(f'{ROOT}/{log}/calibration/egovehicle_SE3_sensor.feather').set_index('sensor_name')
    intr = pd.read_feather(f'{ROOT}/{log}/calibration/intrinsics.feather').set_index('sensor_name')
    out = {}
    for c in CAMS:
        e, i = ext.loc[c], intr.loc[c]
        R = quat(e.qw, e.qx, e.qy, e.qz)  # camera -> ego
        out[c] = dict(R=R, t=np.array([e.tx_m, e.ty_m, e.tz_m]), K=np.array([[i.fx_px, 0, i.cx_px], [0, i.fy_px, i.cy_px], [0, 0, 1]]),
                      dist=np.array([i.k1, i.k2, 0, 0, i.k3]), w=int(i.width_px), h=int(i.height_px))
    return out


def corners(r):
    R = quat(r.qw, r.qx, r.qy, r.qz)
    d = np.array([[sx * r.length_m / 2, sy * r.width_m / 2, sz * r.height_m / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return d @ R.T + [r.tx_m, r.ty_m, r.tz_m]


def project(cam, pts):
    """Ego-frame points -> pixel coords (undistorted pinhole) and depth."""
    pc = (pts - cam['t']) @ cam['R']
    z = pc[:, 2]
    uv = (pc @ cam['K'].T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z


def visibility(cam, agent, blockers):
    """'hidden', 'visible', 'mixed', or None when the agent is not in front of this camera within 30 m."""
    uv, z = project(cam, corners(agent))
    if (z <= 1).any() or np.hypot(agent.tx_m, agent.ty_m) > 30: return None
    x0, y0, x1, y1 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    if x1 < 0 or y1 < 0 or x0 > cam['w'] or y0 > cam['h']: return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if not (0 <= cx < cam['w'] and 0 <= cy < cam['h']): return None
    gx, gy = np.meshgrid(np.linspace(x0, x1, 20), np.linspace(y0, y1, 20))
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    g = np.zeros(len(pts), bool); my_depth = z.mean()
    for b in blockers:
        buv, bz = project(cam, corners(b))
        if (bz <= .5).any() or bz.mean() >= my_depth: continue
        hull = cv2.convexHull(buv.astype(np.float32))  # the box's outline, not its bounding rectangle (no air above the car)
        g |= np.array([cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), False) >= 0 for p in pts])
    f = g.mean()
    return 'hidden' if f > .8 else 'visible' if f < .5 else 'mixed'


def events():
    """Moments an agent goes from hidden (by a vehicle, in every front camera that sees it) to visible."""
    os.makedirs(OUT, exist_ok=True)
    found, quiet = [], []
    for log in sorted(os.listdir(ROOT)):
        ann = pd.read_feather(f'{ROOT}/{log}/annotations.feather'); cams = cameras(log)
        ts = sorted(ann.timestamp_ns.unique())
        state = {}  # track -> list of (t, 'hidden' | 'visible' | other)
        for t, fr in ann.groupby('timestamp_ns'):
            blockers = [r for r in fr.itertuples() if r.category in VEHICLES]
            for a in fr[fr.category.isin(AGENTS)].itertuples():
                v = [visibility(c, a, blockers) for c in cams.values()]
                st = 'visible' if 'visible' in v else 'hidden' if 'hidden' in v and 'mixed' not in v else 'other'
                state.setdefault(a.track_uuid, []).append((t, st, a.category))
        mine = []
        for tr, seq in state.items():
            run = 0
            for (t0, s0, _), (t1, s1, cat) in zip(seq, seq[1:]):
                run = run + (t1 - t0) / 1e9 if s0 == 'hidden' else 0
                if s0 == 'hidden' and s1 == 'visible' and run >= HIDDEN_S and t1 - ts[0] > BEFORE_S * 1e9:
                    mine.append(dict(log=log, track=tr, category=cat, appear_ns=int(t1)))
        found += mine
        if not mine and ts[-1] - ts[0] > 12e9:  # a window from a log where nobody emerges: false-alarm baseline
            quiet.append(dict(log=log, track=None, category=None, appear_ns=int(ts[len(ts) // 2])))
        print(log[:8], len(mine), 'events', flush=True)
    random.seed(0); random.shuffle(quiet)
    json.dump(dict(events=found, empty=quiet[:max(10, len(found) // 2)]), open(f'{OUT}/events.json', 'w'), indent=1)
    print(len(found), 'emergence events;', len(quiet), 'logs with none')


def windows():
    d = json.load(open(f'{OUT}/events.json'))
    return d['events'] + d['empty']


def frames():
    """Every other camera frame (10 Hz, about the app's rate) for BEFORE_S..AFTER_S around each event."""
    ws = windows()
    folders = sorted({f"{SPLIT}{w['log']}/sensors/cameras/{c}/" for w in ws for c in CAMS})
    with ThreadPoolExecutor(16) as ex: listing = dict(zip(folders, ex.map(ls, folders)))  # one listing per drive and camera
    jobs = []
    for w in ws:
        lo, hi = w['appear_ns'] - BEFORE_S * 1e9, w['appear_ns'] + AFTER_S * 1e9
        for c in CAMS:
            keys = [k for k in listing[f"{SPLIT}{w['log']}/sensors/cameras/{c}/"] if lo <= int(k.split('/')[-1][:-4]) <= hi][::2]
            jobs += [(k, f"{ROOT}/{w['log']}/{c}/{k.split('/')[-1]}") for k in keys]
    jobs = list(dict.fromkeys(jobs))  # overlapping windows share frames
    print(len(jobs), 'images', flush=True)
    with ThreadPoolExecutor(48) as ex: list(ex.map(lambda j: get(*j), jobs))  # many small files: latency-bound


# ---------- run the app's logic ----------
def ground_z(ann, t):
    """Road height under the car: median bottom of the vehicles annotated within 20 m."""
    fr = ann[(ann.timestamp_ns == t) & ann.category.isin(VEHICLES)]
    fr = fr[np.hypot(fr.tx_m, fr.ty_m) < 20]
    return float(np.median(fr.tz_m - fr.height_m / 2)) if len(fr) else 0.0


def run():
    import onnxruntime as ort
    sess = ort.InferenceSession('app/assets/shadow.onnx', providers=['CPUExecutionProvider'])
    os.makedirs(f'{OUT}/replay', exist_ok=True)
    subprocess.run(['javac', '-d', 'bench/out/cls', 'app/src/com/faiz/shadow/ShadowLogic.java', 'app/src/com/faiz/shadow/Geo.java',
                    'app/src/com/faiz/shadow/Tracker.java', 'app/tools/Replay.java'], check=True)
    for k, w in enumerate(windows()[:int(os.environ.get('LIMIT', 10 ** 9))]):  # LIMIT=1 to try one window
        name = f"{w['log'][:8]}_{w['appear_ns']}"
        if os.path.exists(f'{OUT}/replay/{name}.jsonl'): continue
        log, cams = w['log'], cameras(w['log'])
        ann = pd.read_feather(f'{ROOT}/{log}/annotations.feather')
        pose = pd.read_feather(f'{ROOT}/{log}/city_SE3_egovehicle.feather')
        gz = ground_z(ann, ann.timestamp_ns.iloc[(ann.timestamp_ns - w['appear_ns']).abs().argmin()])
        files = {c: sorted(os.listdir(f'{ROOT}/{log}/{c}')) if os.path.isdir(f'{ROOT}/{log}/{c}') else [] for c in CAMS}
        if not all(files.values()): continue
        lines, blob = [], bytearray()
        maps = {c: cv2.initUndistortRectifyMap(cams[c]['K'], cams[c]['dist'], None, cams[c]['K'], (cams[c]['w'], cams[c]['h']), cv2.CV_32FC1) for c in CAMS}
        for f in files['ring_front_center']:
            t = int(f[:-4])
            p = pose.iloc[(pose.timestamp_ns - t).abs().argmin()]
            Rp = quat(p.qw, p.qx, p.qy, p.qz)
            lines.append(f'frame {t} {p.tx_m:.3f} {p.ty_m:.3f} {np.arctan2(Rp[1, 0], Rp[0, 0]):.5f}')
            for c in CAMS:
                g = min(files[c], key=lambda x: abs(int(x[:-4]) - t))
                img = cv2.remap(cv2.imread(f'{ROOT}/{log}/{c}/{g}'), *maps[c], cv2.INTER_LINEAR)
                x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (S, S)).astype(np.float32).transpose(2, 0, 1)[None]
                prob = sess.run(None, {'img': x})[0].astype(np.float32).ravel()
                small = cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA).astype(np.int32)
                gray = ((small[..., 2] * 3 + small[..., 1] * 6 + small[..., 0]) // 10).astype(np.int16).ravel()  # same weights as the app
                blob += prob.tobytes() + gray.astype('>i2').tobytes()
                cam = cams[c]; R = cam['R']
                up = R.T @ [0, 0, 1]                                        # ego "up" in camera coords
                fwd = R @ np.array([0, 0, 1.]); fwd[2] = 0; fwd /= np.linalg.norm(fwd)  # camera's ground axes in ego coords
                right = np.array([fwd[1], -fwd[0], 0])
                lines.append(f"cam {c} {cam['K'][0, 0] / cam['w']:.5f} {cam['K'][1, 1] / cam['h']:.5f} {up[0]:.5f} {up[1]:.5f} {up[2]:.5f} "
                             f"{cam['t'][2] - gz:.3f} {cam['t'][0]:.3f} {cam['t'][1]:.3f} {right[0]:.5f} {right[1]:.5f} {fwd[0]:.5f} {fwd[1]:.5f}")
        open(f'{OUT}/replay/{name}.txt', 'w').write('\n'.join(lines) + '\n'); open(f'{OUT}/replay/{name}.bin', 'wb').write(blob)
        with open(f'{OUT}/replay/{name}.jsonl', 'w') as o:
            subprocess.run(['java', '-cp', 'bench/out/cls', 'Replay', f'{OUT}/replay/{name}.txt', f'{OUT}/replay/{name}.bin'], stdout=o, check=True)
        os.remove(f'{OUT}/replay/{name}.bin')
        print(k, name, flush=True)


# ---------- score ----------
def score():
    rows, lead, fa_ep, minutes, hits, quiet_frames, frames_n = [], [], 0, 0, 0, 0, 0
    evs = windows()
    for w in evs:
        name = f"{w['log'][:8]}_{w['appear_ns']}"
        path = f'{OUT}/replay/{name}.jsonl'
        if not os.path.exists(path): continue
        ann = pd.read_feather(f"{ROOT}/{w['log']}/annotations.feather")
        out = [json.loads(l) for l in open(path)]
        minutes += (out[-1]['t'] - out[0]['t']) / 6e10
        frames_n += len(out); quiet_frames += sum(all(q for q in f['quiet']) for f in out)
        first, in_alert, matched_ep = None, False, False
        for f in out:
            near = ann.iloc[(ann.timestamp_ns - f['t']).abs().argsort()[:400]]
            near = near[near.timestamp_ns == near.timestamp_ns.iloc[0]]
            agents = near[near.category.isin(AGENTS)]
            pts = [p for s in f['shadows'] if s['mover'] for p in s['points']]
            def close(r): return pts and min(np.hypot(x - r.tx_m, y - r.ty_m) for x, y in pts) < MATCH_M
            match_me = w['track'] is not None and any(close(r) for r in agents[agents.track_uuid == w['track']].itertuples())
            match_any = any(close(r) for r in agents.itertuples())
            if f['alert'] and match_me and f['t'] < w['appear_ns'] and first is None: first = f['t']
            if f['alert'] and not in_alert: in_alert, matched_ep = True, False
            if in_alert and match_any: matched_ep = True
            if not f['alert'] and in_alert:
                in_alert = False
                if not matched_ep: fa_ep += 1
        if in_alert and not matched_ep: fa_ep += 1
        if w['track'] is not None:
            rows.append((w['log'][:8], w['category'], None if first is None else (w['appear_ns'] - first) / 1e9))
            if first is not None: hits += 1; lead.append((w['appear_ns'] - first) / 1e9)
    n_ev = sum(1 for w in evs if w['track'] is not None and os.path.exists(f"{OUT}/replay/{w['log'][:8]}_{w['appear_ns']}.jsonl"))
    md = [f'# Argoverse 2 early-warning benchmark', '',
          f'- Emergence events scored: **{n_ev}** (pedestrians and cyclists hidden by a vehicle for at least {HIDDEN_S:.0f} s, then visible)',
          f'- Warned before appearing: **{hits} of {n_ev}**' + (f', median lead **{np.median(lead):.1f} s** (range {min(lead):.1f}–{max(lead):.1f} s)' if lead else ''),
          f'- False alert episodes: **{fa_ep}** in {minutes:.1f} min of driving = **{fa_ep / max(minutes, 1e-9):.1f} per minute**',
          f'- Frames where every camera said "can\'t help here": {quiet_frames} of {frames_n} ({100 * quiet_frames / max(frames_n, 1):.0f}%)', '',
          '| log | agent | warned how early |', '|---|---|---|']
    md += [f'| {l} | {c.lower()} | {"–" if x is None else f"{x:.1f} s"} |' for l, c, x in rows]
    open(f'{OUT}/av2_results.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md[:8]))


if __name__ == '__main__':
    {'meta': meta, 'events': events, 'frames': frames, 'run': run, 'score': score}[sys.argv[1]]()
