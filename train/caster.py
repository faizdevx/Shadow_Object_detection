"""Caster classifier: looks at one shadow (the caster not in view) and says what cast it.

No dataset labels shadows by their caster, so this one makes its own: real object outlines from COCO
(person, car, dog, ...) are turned into cast shadows with random sun direction, length, foreshortening,
softness and darkness, laid on real ground/wall texture from the shadow datasets, sometimes half hidden
behind an occluder. The classifier sees only the shadow crop plus its mask, never the object.

python train/caster.py prep     # COCO outlines -> data/coco/silhouettes.npz
python train/caster.py train    # -> app/assets/caster.onnx
"""
import json, os, random, sys
import cv2, numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
KINDS = ['Person', 'Vehicle', 'Bike / motorbike', 'Animal', 'Pole / sign', 'Other object']
GROUP = {'person': 0, 'car': 1, 'bus': 1, 'truck': 1, 'train': 1, 'bicycle': 2, 'motorcycle': 2,
         **{a: 3 for a in ('bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe')}}
SKIP = {'airplane', 'boat', 'traffic light', 'stop sign', 'parking meter', 'kite', 'frisbee', 'sports ball', 'tie',
        'fork', 'knife', 'spoon', 'scissors', 'toothbrush', 'mouse', 'remote', 'cell phone', 'book', 'clock',
        'hair drier', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake'}
P = 112      # classifier input
SIL = 96     # stored silhouette size (longer side)
NPZ = 'data/coco/silhouettes.npz'
REAL = 'data/caster_real.npz'  # from train/pseudo.py


def prep():
    out = {k: [] for k in range(len(KINDS))}
    for split in ('train2017', 'val2017'):
        d = json.load(open(f'data/coco/annotations/instances_{split}.json'))
        cats = {c['id']: c['name'] for c in d['categories']}
        imgs = {i['id']: (i['width'], i['height']) for i in d['images']}
        for a in d['annotations']:
            name = cats[a['category_id']]
            if a['iscrowd'] or name in SKIP or a['area'] < 2500 or not isinstance(a['segmentation'], list): continue
            x, y, w, h = a['bbox']; W, H = imgs[a['image_id']]
            if x < 3 or y < 3 or x + w > W - 3 or y + h > H - 3: continue  # cut by the photo edge = wrong outline
            if a['area'] < .35 * w * h and GROUP.get(name, 5) != 3: continue  # badly occluded or spindly outline
            k = GROUP.get(name, 5)
            if sum(v == (split == 'val2017') for _, v in out[k][-25000:]) >= (2000 if split == 'val2017' else 20000): continue
            s = SIL / max(w, h)
            m = np.zeros((max(int(h * s), 1) + 2, max(int(w * s), 1) + 2), np.uint8)
            for poly in a['segmentation']:
                pts = ((np.array(poly).reshape(-1, 2) - [x, y]) * s + 1).astype(np.int32)
                cv2.fillPoly(m, [pts], 1)
            out[k].append((m, split == 'val2017'))
        print(split, {KINDS[k]: len(v) for k, v in out.items()}, flush=True)
    sils, cls, val = [], [], []
    for k, v in out.items():
        for m, isv in v: sils.append(m); cls.append(k); val.append(isv)
    np.savez_compressed(NPZ, sils=np.array(sils, dtype=object), cls=np.array(cls), val=np.array(val))


def pole():
    """Synthetic street pole: a thin shaft, sometimes with a sign, lamp arm or light box on top."""
    h = random.randint(70, 96); w = random.randint(2, 5)
    m = np.zeros((h + 2, 60), np.uint8); cx = 30
    m[h // 6:h, cx - w // 2:cx + w // 2 + 1] = 1
    top = random.random()
    if top < .35: cv2.circle(m, (cx, h // 6), random.randint(7, 14), 1, -1)                          # round sign
    elif top < .6: cv2.rectangle(m, (cx - random.randint(6, 14), 2), (cx + random.randint(6, 14), h // 6 + 6), 1, -1)  # plate
    elif top < .8:                                                                                    # street lamp
        L = random.randint(10, 25) * random.choice((-1, 1))
        cv2.line(m, (cx, h // 6), (cx + L, h // 6 - 4), 1, 2); cv2.ellipse(m, (cx + L, h // 6), (5, 3), 0, 0, 360, 1, -1)
    else: m[2:h // 6, cx - w // 2:cx + w // 2 + 1] = 1                                                # bare pole
    ys, xs = np.where(m); return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def patch(bg, bgm, rng, size=None):
    """A square patch of bg whose own shadow mask is (nearly) empty, so the only shadow is the one we draw."""
    for _ in range(20):
        bs = size or rng.randint(64, min(bg.shape[:2]))
        by, bx = rng.randint(0, bg.shape[0] - bs), rng.randint(0, bg.shape[1] - bs)
        if bgm is None or bgm[by:by + bs, bx:bx + bs].mean() < .02: break
    return bg[by:by + bs, bx:bx + bs]


def render(sil, bg, bgm, rng=random):
    """sil: caster outline (1 = object), bg: HxWx3 texture, bgm: its shadow mask. Returns (RGB P x P crop, mask P x P)."""
    ys, xs = np.where(sil)
    fy = ys.max(); fx = xs[ys >= fy - 2].mean()          # foot: bottom of the object
    az = rng.uniform(-150, 150) * np.pi / 180            # 0 = shadow falls straight "down" the image
    L, Wd = rng.uniform(.4, 2.2), rng.uniform(.75, 1.1)  # sun elevation -> length; slight width change
    dirv = np.array([np.sin(az), np.cos(az)]); perp = np.array([dirv[1], -dirv[0]])
    M = np.stack([Wd * perp, -L * dirv], 1)               # columns: image-x, image-y of the outline
    if rng.random() < .7: M = np.diag([1, rng.uniform(.3, 1)]) @ M  # ground seen at an angle
    M = M @ np.array([[1, rng.uniform(-.25, .25)], [0, 1]])
    pts = np.stack([xs - fx, ys - fy], 1) @ M.T
    span = (pts.max(0) - pts.min(0)).max() + 1e-6
    scale = 200 / span
    A = np.hstack([M * scale, np.zeros((2, 1))])
    A[:, 2] = 128 - ((pts.min(0) + pts.max(0)) / 2) * scale - A[:, :2] @ np.array([fx, fy])  # shadow centred in 256x256
    sh = cv2.warpAffine(sil.astype(np.float32), A.astype(np.float32), (256, 256), flags=cv2.INTER_LINEAR)
    sh = (sh > .5).astype(np.float32)
    if sh.sum() < 30: return None
    yy, xx = np.where(sh > 0)
    cy, cx, side = (yy.min() + yy.max()) / 2, (xx.min() + xx.max()) / 2, max(np.ptp(yy), np.ptp(xx)) + 1
    side = int(side * (1 + 2 * rng.uniform(.1, .35)))     # the app crops the blob's square box + margin
    y0, x0 = int(cy - side / 2 + rng.uniform(-.08, .08) * side), int(cx - side / 2 + rng.uniform(-.08, .08) * side)
    pad = side
    sh = np.pad(sh, pad)[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    sh = cv2.resize(sh, (P, P), interpolation=cv2.INTER_AREA)
    # texture, then the shadow: soft edge, random darkness, a little blue from skylight
    img = cv2.resize(patch(bg, bgm, rng), (P, P)).astype(np.float32)
    soft = cv2.GaussianBlur(sh, (0, 0), rng.uniform(.3, 4)) if rng.random() < .9 else sh
    dark = rng.uniform(.4, .75) * np.array([rng.uniform(.85, 1), rng.uniform(.9, 1), 1.0])
    img = img * (1 - soft[..., None] * dark)
    mask = sh > .5
    if rng.random() < .4:  # an occluder (car, wall, book) hides the caster's end of the shadow
        foot = np.array(A[:, :2] @ np.array([fx, fy]) + A[:, 2]); f = (foot - [x0, y0]) * P / side
        r = rng.uniform(.15, .45) * P
        oy0, ox0 = int(np.clip(f[1] - r, 0, P)), int(np.clip(f[0] - r, 0, P))
        oy1, ox1 = int(np.clip(f[1] + r, 0, P)), int(np.clip(f[0] + r, 0, P))
        if (oy1 - oy0) * (ox1 - ox0) > 0 and mask[oy0:oy1, ox0:ox1].sum() < .6 * mask.sum():
            img[oy0:oy1, ox0:ox1] = cv2.resize(patch(bg, bgm, rng), (ox1 - ox0, oy1 - oy0)) * rng.uniform(.5, 1.1)
            mask[oy0:oy1, ox0:ox1] = False
    # the app's mask comes from a 64x64 map, so it is blocky at the blob's scale
    g = rng.randint(6, 28)
    m = cv2.resize(cv2.resize(mask.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA), (P, P), interpolation=cv2.INTER_LINEAR)
    img = np.clip(img * rng.uniform(.7, 1.3) + rng.uniform(-20, 20) + np.random.randn(*img.shape) * rng.uniform(0, 6), 0, 255)
    return img.astype(np.uint8), (m > .5).astype(np.uint8)


class DS(torch.utils.data.Dataset):
    def __init__(s, sils, cls, bgs, n, seed=None): s.sils, s.cls, s.bgs, s.n, s.seed = sils, cls, bgs, n, seed
    def __len__(s): return s.n
    def __getitem__(s, i):
        rng = random.Random(s.seed * 100000 + i) if s.seed is not None else random
        while True:
            k = rng.randrange(len(KINDS))
            sil = pole() if k == 4 else s.sils[rng.choice(s.cls[k])]
            if rng.random() < .5: sil = sil[:, ::-1]
            im, mk = rng.choice(s.bgs)
            r = render(sil, cv2.cvtColor(cv2.imread(im), cv2.COLOR_BGR2RGB), cv2.imread(mk, 0) > 127, rng)
            if r is not None: break
        x = np.concatenate([r[0].astype(np.float32), r[1][..., None].astype(np.float32) * 255], -1)
        return torch.from_numpy(x).permute(2, 0, 1), k


class Net(nn.Module):
    """EfficientNet-B0 on RGB + shadow mask, 0..255 in, class logits out."""
    def __init__(s, pretrained=True):
        super().__init__()
        s.m = timm.create_model('efficientnet_b0', pretrained=pretrained, num_classes=len(KINDS), in_chans=4, drop_path_rate=.1)
        s.register_buffer('mean', torch.tensor([123.7, 116.3, 103.5, 127.5]).view(1, 4, 1, 1))
        s.register_buffer('std', torch.tensor([58.4, 57.1, 57.4, 127.5]).view(1, 4, 1, 1))
    def forward(s, x): return s.m((x - s.mean) / s.std)


class Flip(nn.Module):
    """Log of the probabilities averaged over the crop and its mirror image; this is what ships."""
    def __init__(s, net): super().__init__(); s.net = net
    def forward(s, x): return ((s.net(x).softmax(1) + s.net(x.flip(3)).softmax(1)) / 2).log()


def aug(x):
    """Random turn, scale, shift, mirror, colour, grey, blur and a blanked box, on the GPU. x: B x P x P x 4 uint8."""
    B, d = len(x), x.device; x = x.permute(0, 3, 1, 2).float(); rnd = lambda *n: torch.rand(*n, device=d)
    sc = rnd(B) * .45 + .7; an = (rnd(B) - .5) * .7; fl = (rnd(B) < .5) * 2. - 1
    t = (rnd(B, 2) * 2 - 1) * (1 - sc).clamp(min=0)[:, None]
    th = torch.stack([torch.stack([sc * an.cos() * fl, -sc * an.sin(), t[:, 0]], 1),
                      torch.stack([sc * an.sin() * fl, sc * an.cos(), t[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='reflection', align_corners=False)
    x[:, 3] = (x[:, 3] > 127) * 255.
    c = x[:, :3] * (rnd(B, 1, 1, 1) * .6 + .7) + rnd(B, 1, 1, 1) * 40 - 20
    c = c * (1 + .25 * (rnd(B, 3, 1, 1) - .5))
    c = torch.where(rnd(B, 1, 1, 1) < .2, c.mean(1, keepdim=True).expand_as(c), c)
    c = torch.where(rnd(B, 1, 1, 1) < .25, F.avg_pool2d(F.avg_pool2d(c, 3, 1, 1), 3, 1, 1), c)
    x[:, :3] = c.clamp(0, 255)
    for i in range(0, B, 3):
        h = random.randint(15, 50); y, q = random.randint(0, P - h), random.randint(0, P - h)
        x[i, :3, y:y + h, q:q + h] = x[i, :3].mean((1, 2), keepdim=True); x[i, 3, y:y + h, q:q + h] = 0
    return x


def backgrounds():
    from train import pairs, shrink_item
    return [shrink_item(i)[:2] for i in pairs('data') if i[2] is None]  # (image, shadow mask) of SBU/ViSha/CVSD


def crop(img, mask, margin=.25):
    """Square crop around a shadow mask, like the app: (RGB P x P, mask P x P). img HxWx3 RGB, mask HxW bool."""
    ys, xs = np.where(mask)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    H, W = mask.shape
    side = min(int(max(np.ptp(ys), np.ptp(xs)) * (1 + 2 * margin)) + 2, H, W)
    y0, x0 = int(np.clip(cy - side / 2, 0, H - side)), int(np.clip(cx - side / 2, 0, W - side))  # slide inside the photo
    im, m = img[y0:y0 + side, x0:x0 + side], mask[y0:y0 + side, x0:x0 + side].astype(np.uint8)
    return cv2.resize(im, (P, P), interpolation=cv2.INTER_AREA), cv2.resize(m, (P, P), interpolation=cv2.INTER_NEAREST)


def real_test(net, items, labels, base):
    """Hand-labelled real shadows. 'hidden' paints the caster out (cv2.inpaint), the case the app is for."""
    res = {'as photographed': [], 'caster painted out': []}
    for i, k in labels.items():
        im_p, c_p, j = items[i]
        img = cv2.cvtColor(cv2.imread(os.path.join(base, im_p)), cv2.COLOR_BGR2RGB)
        _, cl, st, _ = cv2.connectedComponentsWithStats((cv2.imread(os.path.join(base, c_p), 0) > 127).astype(np.uint8))
        sh = cl == 1 + int(np.argmax(st[1:, 4]))  # the item is the photo's largest cast shadow
        obj = cv2.imread(os.path.join(base, c_p.replace('cast/', 'objectmask/')), 0) > 127
        s = 640 / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s); sh = cv2.resize(sh.astype(np.uint8), None, fx=s, fy=s) > 0
        obj = cv2.resize(obj.astype(np.uint8), (img.shape[1], img.shape[0])) > 0
        # the app's mask comes from a 64x64 map of the whole photo
        coarse = cv2.resize(cv2.resize(sh.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA), (img.shape[1], img.shape[0])) > .5
        if not coarse.any(): coarse = sh
        hid = cv2.inpaint(img, cv2.dilate(obj.astype(np.uint8), np.ones((9, 9), np.uint8)), 7, cv2.INPAINT_TELEA)
        for name, im in (('as photographed', img), ('caster painted out', hid)):
            c, m = crop(im, coarse)
            x = torch.from_numpy(np.concatenate([c.astype(np.float32), m[..., None].astype(np.float32) * 255], -1)).permute(2, 0, 1)[None]
            with torch.no_grad(): p = torch.softmax(net(x), 1)[0].numpy()
            res[name].append((k, p))
    for name, r in res.items():
        y = np.array([k for k, _ in r]); p = np.array([q for _, q in r])
        top1 = (p.argmax(1) == y).mean(); top2 = np.mean([k in np.argsort(-q)[:2] for k, q in r])
        per = {KINDS[k]: f'{(p[y == k].argmax(1) == k).mean():.0%} of {(y == k).sum()}' for k in range(len(KINDS)) if (y == k).any()}
        print(f'real shadows, {name}: top-1 {top1:.0%}, top-2 {top2:.0%}  |  {per}')


if __name__ == '__main__':
    if sys.argv[1] == 'prep': prep(); sys.exit()
    if sys.argv[1] == 'real':  # python train/caster.py real <items.json> <labels.py>
        import importlib.util, glob
        sp = importlib.util.spec_from_file_location('lab', sys.argv[3]); lab = importlib.util.module_from_spec(sp); sp.loader.exec_module(lab)
        net = Net(False); net.load_state_dict(torch.load('train/caster.pt')); net = Flip(net).eval()
        base = os.path.dirname(glob.glob('data/castattached/**/Three_test_data.csv', recursive=True)[0])
        real_test(net, json.load(open(sys.argv[2])), lab.L, base); sys.exit()
    d = np.load(NPZ, allow_pickle=True); sils, cls, val = d['sils'], d['cls'], d['val']
    bgs = backgrounds(); random.seed(0); random.shuffle(bgs); nb = len(bgs) // 10
    split = lambda v: [[i for i in range(len(sils)) if cls[i] == k and val[i] == v] for k in range(len(KINDS))]
    tr = DS(sils, split(False), bgs[nb:], 60000); va = DS(sils, split(True), bgs[:nb], 3000, seed=1)
    if sys.argv[1] == 'show':  # contact sheet of rendered samples
        rows = []
        for r in range(6):
            row = []
            for c in range(8):
                x, k = tr[r * 8 + c]; im = x[:3].permute(1, 2, 0).numpy().astype(np.uint8).copy()
                cv2.putText(im, KINDS[k][:10], (2, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1)
                row.append(im)
            rows.append(np.hstack(row))
        cv2.imwrite(sys.argv[2], cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)); sys.exit()
    # Real shadows labelled by train/pseudo.py; a seventh of the photos (whole clips for video, so near-identical frames
    # never land on both sides) is held out. Synthetic ones stay at 25% of draws: they are the only Pole / sign
    # examples, and mixing all classes keeps "looks synthetic" from meaning "pole".
    from train import pairs
    ps = pairs('data'); r = np.load(REAL); rx, ry = r['x'], r['y']
    video = lambda p: 'visha' in p or 'cvsd' in p
    grp = np.array([os.path.dirname(ps[i][0]) if video(ps[i][0]) else str(i) for i in r['src']])
    u = np.unique(grp); hold = np.isin(grp, np.random.RandomState(0).choice(u, len(u) // 7, replace=False))
    hidden = np.arange(len(rx)) % 2 == 1  # pseudo.py stores as photographed, then painted out
    sx, sy = [], []
    for x, y in torch.utils.data.DataLoader(DS(sils, split(False), bgs, 9000), 50, num_workers=6):
        sx.append(x.byte().permute(0, 2, 3, 1).numpy()); sy.append(y.numpy())
    sx, sy = np.concatenate(sx), np.concatenate(sy)
    cnt = np.bincount(ry[~hold], minlength=len(KINDS)).astype(float)
    w = torch.from_numpy(np.concatenate([.75 / np.maximum(cnt[ry[~hold]], 1) / (cnt > 0).sum(), np.full(len(sy), .25 / len(sy))]))
    tx = torch.from_numpy(np.concatenate([rx[~hold], sx])).cuda(); ty = torch.from_numpy(np.concatenate([ry[~hold], sy])).cuda()
    keep = hold & hidden; vx, vy = torch.from_numpy(rx[keep]), ry[keep]
    print('train', int((~hold).sum()), 'val', int(keep.sum()), 'per class', cnt.astype(int).tolist(), flush=True)
    net = Net().cuda(); ema = timm.utils.ModelEmaV2(net, .998); ep = int(os.environ.get('EPOCHS', 16)); n = 40000 // 64
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=ep * n); scaler = torch.amp.GradScaler('cuda')
    best = 0
    for e in range(ep):
        net.train(); idx = torch.multinomial(w, n * 64, True).cuda()
        for i in range(n):
            j = idx[i * 64:i * 64 + 64]
            with torch.autocast('cuda', torch.float16): l = F.cross_entropy(net(aug(tx[j])), ty[j], label_smoothing=.1)
            opt.zero_grad(); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step(); ema.update(net)
        m = Flip(ema.module).eval()
        with torch.no_grad(): p = np.concatenate([m(b.cuda().permute(0, 3, 1, 2).float()).argmax(1).cpu().numpy() for b in vx.split(128)])
        acc, bal = (p == vy).mean(), np.mean([(p[vy == k] == k).mean() for k in range(len(KINDS)) if (vy == k).any()])
        print(f'epoch {e} loss {l.item():.3f} hidden val acc {acc:.3f} balanced {bal:.3f}', flush=True)
        if acc + bal > best: best = acc + bal; torch.save(ema.module.state_dict(), 'train/caster.pt')
    net.load_state_dict(torch.load('train/caster.pt')); net = Flip(net.cpu()).eval()
    # input: 1x4x112x112 (RGB 0..255 + shadow mask 0/255), output: 1x6 probabilities
    torch.onnx.export(nn.Sequential(net, nn.Softmax(1)), torch.zeros(1, 4, P, P), 'app/assets/caster.onnx',
                      input_names=['crop'], output_names=['prob'], opset_version=17, dynamo=False)
    print('-> app/assets/caster.onnx')
    if len(sys.argv) > 3:  # hand-labelled real test: python train/caster.py train <items.json> <labels.py>
        import importlib.util, glob
        sp = importlib.util.spec_from_file_location('lab', sys.argv[3]); lab = importlib.util.module_from_spec(sp); sp.loader.exec_module(lab)
        real_test(net, json.load(open(sys.argv[2])), lab.L, os.path.dirname(glob.glob('data/castattached/**/Three_test_data.csv', recursive=True)[0]))

