"""Train a small shadow segmenter for the phone and export it to ONNX.

Output channels (sigmoid): 0 = any shadow, 1 = cast shadow, 2 = caster object,
3 = cast shadow whose caster is out of frame ("orphan").
SBU / ViSha / CVSD only teach channel 0. The cast/attached set teaches 1-3: random crops that cut a
shadow's caster away make orphan examples, crops that keep it make non-orphan ones.

python train/train.py --data data --epochs 20
"""
import argparse, csv, glob, hashlib, os, random, time
from multiprocessing import Pool
import cv2, numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F

S = 256  # model input size; the app uses the same value


def pairs(root):
    """-> list of (img, shadow, cast, obj); missing masks are None."""
    out = []
    # SBU: */ShadowImages/x.jpg + */ShadowMasks/x.png
    for im in glob.glob(f'{root}/sbu/**/ShadowImages/*.jpg', recursive=True):
        m = im.replace('ShadowImages', 'ShadowMasks')[:-4] + '.png'
        if os.path.exists(m): out.append((im, m, None, None))
    # ViSha / CVSD: */images/<clip>/x.jpg + */labels/<clip>/x.png; neighbouring frames are near-duplicates,
    # so ViSha keeps every 4th (CVSD was already downloaded as every 8th)
    for ds, step in (('visha', 4), ('cvsd', 1)):
        for im in sorted(glob.glob(f'{root}/{ds}/**/images/*/*.jpg', recursive=True))[::step]:
            m = im.replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep).replace('/images/', '/labels/')[:-4] + '.png'
            if os.path.exists(m): out.append((im, m, None, None))
    # cast/attached: CSV with img,cast,attached,object columns (paths relative to the csv's folder)
    for c in glob.glob(f'{root}/castattached/**/Three_train_data.csv', recursive=True):
        base = os.path.dirname(c)
        for r in csv.DictReader(open(c)):
            p = {k: os.path.join(base, r[k]) for k in ('img', 'cast', 'object') if r.get(k)}
            # their shadow masks skip unassigned scene shadows, so they only teach channels 1-2
            if all(os.path.exists(v) for v in p.values()): out.append((p['img'], None, p['cast'], p['object']))
    return out


C = int(S * 1.4)  # largest training scale
CACHE = os.environ.get('SHADOW_CACHE', os.path.join('data', '_cache'))  # put it on an SSD if data/ is on a HDD


def shrink(p, mask):
    """C x C copy in CACHE; decoding full-size files made each epoch 10x slower."""
    if p is None: return None
    q = os.path.join(CACHE, hashlib.md5(p.encode()).hexdigest() + '.png')
    if not os.path.exists(q):
        x = cv2.imread(p, cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR)
        cv2.imwrite(q, cv2.resize(x, (C, C), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA))
    return q


def shrink_item(it): return (shrink(it[0], False),) + tuple(shrink(m, True) for m in it[1:])


def pairs_of(cast, obj):
    """Each cast-shadow blob with the caster blobs touching it (None if it touches none)."""
    n, cl = cv2.connectedComponents((cast > .5).astype(np.uint8))
    _, ol = cv2.connectedComponents((obj > .5).astype(np.uint8))
    r = max(3, int(.025 * max(cast.shape)))  # a caster touches its shadow, give or take a mask's sloppiness
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    r2 = 3 * r; k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))
    out = []
    for i in range(1, n):
        c = cl == i
        objs = np.unique(ol[cv2.dilate(c.astype(np.uint8), k) > 0]); objs = objs[objs > 0]
        # what matters is the caster's part next to its shadow (a tree cut off at the top is still seen at its foot)
        o = np.isin(ol, objs) & (cv2.dilate(c.astype(np.uint8), k2) > 0) if len(objs) else None
        out.append((c, o, c, o))  # shadow, caster near it, and the parts of each still visible
    return out


def orphan(prs, shape, box):
    """Channel-3 label inside box (y0, y1, x0, x1): 1 = cast shadow whose caster is (almost) cut out of the box,
    0 = everything else, -1 = ignore (shadow touches no caster, or caster only half visible)."""
    y0, y1, x0, x1 = box
    out = np.zeros(shape, np.float32)
    for c, o, cv, ov in prs:
        if o is None: out[cv] = -1; continue
        vis = ov[y0:y1, x0:x1].sum() / o.sum()
        out[cv] = 1 if vis < .15 and cv[y0:y1, x0:x1].sum() > .3 * c.sum() else 0 if vis > .6 else -1
    return out[y0:y1, x0:x1]


def rd(p):
    if p is None: return None
    return (cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)


class DS(torch.utils.data.Dataset):
    def __init__(s, items, train): s.items, s.train = items, train
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        im, sh, ca, ob = s.items[i]
        x = cv2.cvtColor(cv2.imread(im), cv2.COLOR_BGR2RGB)
        h, w = x.shape[:2]
        ms = [rd(m) for m in (sh, ca, ob)]
        ms = [cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) if m is not None else np.zeros((h, w), np.float32) for m in ms]
        paired = ca is not None and ob is not None
        valid = np.array([sh is not None, ca is not None, ob is not None, paired], np.float32)
        box, prs = (0, h, 0, w), pairs_of(ms[1], ms[2]) if paired else []
        if s.train and prs and random.random() < .3:
            # hide a caster behind "cover": a patch copied from elsewhere in the photo (the pedestrian-behind-a-car case)
            c, o = random.choice(prs)[:2]
            if o is not None:
                ys, xs = np.where(o); m = max(2, int(.1 * max(np.ptp(ys), np.ptp(xs))))
                py0, py1, px0, px1 = max(ys.min() - m, 0), min(ys.max() + m + 1, h), max(xs.min() - m, 0), min(xs.max() + m + 1, w)
                cover = np.zeros((h, w), bool); cover[py0:py1, px0:px1] = True
                if (c & cover).sum() < .3 * c.sum() and py1 - py0 < h and px1 - px0 < w:
                    sy, sx = random.randint(0, h - (py1 - py0)), random.randint(0, w - (px1 - px0))
                    x = x.copy(); x[py0:py1, px0:px1] = x[sy:sy + py1 - py0, sx:sx + px1 - px0]
                    for m_ in ms: m_[cover] = 0  # nothing under the cover is visible any more
                    prs = [(c_, o_, c_ & ~cover, None if o_ is None else o_ & ~cover) for c_, o_, _, _ in prs]
        if s.train:
            sc = random.uniform(1.0, 1.4); bh, bw = int(h / sc), int(w / sc)
            box = (y0 := random.randint(0, h - bh), y0 + bh, x0 := random.randint(0, w - bw), x0 + bw)
            if prs and random.random() < .5:  # look for a crop that keeps a shadow but cuts its caster away
                for _ in range(30):
                    bh, bw = int(h * random.uniform(.3, .9)), int(w * random.uniform(.3, .9))
                    b = (y0 := random.randint(0, h - bh), y0 + bh, x0 := random.randint(0, w - bw), x0 + bw)
                    if (orphan(prs, (h, w), b) == 1).any(): box = b; break
        o = orphan(prs, (h, w), box) if paired else np.zeros((box[1] - box[0], box[3] - box[2]), np.float32)
        y = np.stack([m[box[0]:box[1], box[2]:box[3]] for m in ms] + [o], -1)
        x = cv2.resize(x[box[0]:box[1], box[2]:box[3]], (S, S)); y = cv2.resize(y, (S, S), interpolation=cv2.INTER_NEAREST)
        if s.train:
            if random.random() < .5: x, y = x[:, ::-1], y[:, ::-1]
            x = np.clip(x * random.uniform(.7, 1.3) + random.uniform(-20, 20), 0, 255)  # lamp vs daylight exposure
        x = torch.from_numpy(np.ascontiguousarray(x, np.float32)).permute(2, 0, 1)  # 0..255, normalised inside the model
        return x, torch.from_numpy(np.ascontiguousarray(y)).permute(2, 0, 1), torch.from_numpy(valid)


class Net(nn.Module):
    """MobileNetV3 encoder + tiny FPN decoder, output at 1/4 resolution (64x64)."""
    def __init__(s, pretrained=True):
        super().__init__()
        s.enc = timm.create_model('mobilenetv3_large_100', pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))
        ch = s.enc.feature_info.channels()
        s.lat = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in ch)
        s.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 4, 1))
        s.register_buffer('mean', torch.tensor([123.7, 116.3, 103.5]).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor([58.4, 57.1, 57.4]).view(1, 3, 1, 1))
    def forward(s, x):
        f = s.enc((x - s.mean) / s.std)
        y = s.lat[-1](f[-1])
        for l, t in zip(reversed(s.lat[:-1]), reversed(f[:-1])):
            y = F.interpolate(y, size=t.shape[-2:], mode='bilinear', align_corners=False) + l(t)
        return s.head(y)  # logits, (B,4,S/4,S/4)


def loss_fn(lo, y, v):
    # orphan labels carry -1 = ignore, so they are downsampled by picking, not averaging
    y = torch.cat([F.interpolate(y[:, :3], size=lo.shape[-2:], mode='area'), F.interpolate(y[:, 3:], size=lo.shape[-2:], mode='nearest')], 1)
    keep = (y >= 0).float(); y = y.clamp(min=0)
    vm = v[:, :, None, None] * keep
    pos = ((y * vm).sum((0, 2, 3)) / vm.sum((0, 2, 3)).clamp(min=1)).clamp(.05, .95).view(1, 4, 1, 1)
    w = torch.where(y > .5, 1 - pos, pos) * 2 * keep  # per-channel class balance
    l = F.binary_cross_entropy_with_logits(lo, y, weight=w, reduction='none').mean((2, 3)) * v
    return l.sum() / v.sum()


def ber(p, y):
    """Balanced error rate on channel 0, the standard shadow-detection metric."""
    y = F.interpolate(y[:, :1], size=p.shape[-2:], mode='area') > .5; p = p[:, :1] > .5
    tp, tn = (p & y).sum().item(), (~p & ~y).sum().item()
    return 100 * (1 - .5 * (tp / max(y.sum().item(), 1) + tn / max((~y).sum().item(), 1)))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--data', default='data'); a.add_argument('--epochs', type=int, default=20)
    a.add_argument('--out', default='app/assets/shadow.onnx'); a = a.parse_args()
    items = pairs(a.data); random.seed(0); random.shuffle(items)
    # hold out the datasets' own test splits (whole clips), so val frames are not neighbours of train frames
    val = [i for i in items if 'test' in i[0].lower()]
    tr = [i for i in items if i not in val]
    print('train', len(tr), 'val', len(val), 'with cast/object labels', sum(i[2] is not None for i in tr), flush=True)
    os.makedirs(CACHE, exist_ok=True)
    with Pool(8) as pool: tr, val = pool.map(shrink_item, tr, 64), pool.map(shrink_item, val[:1500], 64)
    assert tr and val, 'no data found'
    tl = torch.utils.data.DataLoader(DS(tr, True), 24, shuffle=True, num_workers=4, drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(DS(val, False), 24, num_workers=2)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * len(tl))
    scaler = torch.amp.GradScaler()
    best = 1e9
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        for x, y, v in tl:
            x, y, v = x.to(dev), y.to(dev), v.to(dev)
            with torch.autocast(dev, torch.float16): lo = net(x)
            l = loss_fn(lo.float(), y, v)
            opt.zero_grad(); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step()
        net.eval(); b = []
        with torch.no_grad():
            for x, y, v in vl: b.append(ber(torch.sigmoid(net(x.to(dev))), y.to(dev)))
        b = sum(b) / len(b)
        print(f'epoch {ep} loss {l.item():.3f} val BER {b:.2f} ({time.time() - t0:.0f}s)', flush=True)
        if b < best: best = b; torch.save(net.state_dict(), 'train/best.pt')
    net.load_state_dict(torch.load('train/best.pt')); net.cpu().eval()
    # input: 1x3x256x256 RGB 0..255 (NCHW); output: 1x4x64x64 probabilities
    torch.onnx.export(nn.Sequential(net, nn.Sigmoid()), torch.zeros(1, 3, S, S), a.out, input_names=['img'], output_names=['prob'], opset_version=17, dynamo=False)
    print('best val BER', round(best, 2), '->', a.out)
