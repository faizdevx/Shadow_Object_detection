"""Per-dataset BER on held-out test splits, plus cast/caster IoU on the cast/attached test CSV.
python train/evaluate.py"""
import csv, glob, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from train import Net, S, pairs

net = Net(pretrained=False); net.load_state_dict(torch.load('train/best.pt')); net.eval().cuda()


def pred(path):
    x = cv2.resize(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), (S, S)).astype(np.float32)
    with torch.no_grad(): return torch.sigmoid(net(torch.from_numpy(x).permute(2, 0, 1)[None].cuda()))[0].cpu().numpy()


def gt(path): return cv2.resize((cv2.imread(path, 0) > 127).astype(np.uint8), (S // 4, S // 4), interpolation=cv2.INTER_AREA) > 0


for name in ('sbu', 'visha', 'cvsd'):
    tp = tn = P = Nn = 0
    items = [i for i in pairs('data') if f'{os.sep}{name}' in i[0] or f'/{name}' in i[0]]
    items = [i for i in items if 'test' in i[0].lower()][::2]
    for im, m, _, _ in items:
        p, y = pred(im)[0] > .5, gt(m)
        tp += (p & y).sum(); tn += (~p & ~y).sum(); P += y.sum(); Nn += (~y).sum()
    print(f'{name:6s} test BER {100 * (1 - .5 * (tp / P + tn / Nn)):.2f}  ({len(items)} images)')

c = glob.glob('data/castattached/**/Three_test_data.csv', recursive=True)[0]; base = os.path.dirname(c)
iou = {1: [0, 0], 2: [0, 0]}
for r in csv.DictReader(open(c)):
    p = pred(os.path.join(base, r['img']))
    for ch, kk in ((1, 'cast'), (2, 'object')):
        y = gt(os.path.join(base, r[kk])); q = p[ch] > .5
        iou[ch][0] += (q & y).sum(); iou[ch][1] += (q | y).sum()
print(f'cast/attached test: cast-shadow IoU {iou[1][0] / iou[1][1]:.2f}, caster-object IoU {iou[2][0] / iou[2][1]:.2f}')

# Caster out of frame: old hand rule vs the learned channel 3, on unseen test images with the same crops/covers as
# training (seeded). One score per ground-truth cast-shadow blob; label 1 = its caster was cut away or covered.
from train import DS, shrink_item
import random
random.seed(0)
test = [shrink_item((os.path.join(base, r['img']), None, os.path.join(base, r['cast']), os.path.join(base, r['object'])))
        for r in csv.DictReader(open(c))]
ds = DS(test, True)
scores = {'old rule': [], 'learned': [], 'combined': []}; labels = []
k = np.ones((7, 7), np.uint8)  # the app's 3-cell ring
for rep in range(4):
    for i in range(len(ds)):
        x, y, _ = ds[i]
        with torch.no_grad(): p = torch.sigmoid(net(x[None].cuda()))[0].cpu().numpy()
        lab = torch.nn.functional.interpolate(y[None, 3:], size=p.shape[1:], mode='nearest')[0, 0].numpy()
        cast = torch.nn.functional.interpolate(y[None, 1:2], size=p.shape[1:], mode='area')[0, 0].numpy() > .5
        n, cl = cv2.connectedComponents(cast.astype(np.uint8))
        for j in range(1, n):
            m = cl == j
            if m.sum() < 4: continue
            l = np.median(lab[m])
            if l < 0: continue
            ring = (cv2.dilate(m.astype(np.uint8), k) > 0) & ~m
            scores['old rule'].append(p[1][m].mean() * (1 - (p[2][ring].max() if ring.any() else 0)))
            seen = p[2][ring].max() if ring.any() else 0
            scores['learned'].append(p[3][m].mean()); scores['combined'].append(p[3][m].mean() * (1 - seen)); labels.append(l > .5)
labels = np.array(labels)
print(f'caster-out-of-frame test: {labels.sum()} hidden-caster shadows, {(~labels).sum()} with caster in view')
for name, sc in scores.items():
    sc = np.array(sc); order = np.argsort(sc); ranks = np.empty(len(sc)); ranks[order] = np.arange(len(sc))
    auc = (ranks[labels].mean() - (labels.sum() - 1) / 2) / (~labels).sum()
    acc = ((sc > .5) == labels).mean()
    hit = (sc[labels] > .5).mean(); fa = (sc[~labels] > .5).mean()
    print(f'  {name:9s} AUC {auc:.2f}  at 0.5: caught {hit:.0%} of hidden casters, false alarms {fa:.0%}')
    for t in np.linspace(.3, .95, 14):
        print(f'      cut {t:.2f}: caught {(sc[labels] > t).mean():.0%}, false alarms {(sc[~labels] > t).mean():.0%}')
