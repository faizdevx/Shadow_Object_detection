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
    for ch, k in ((1, 'cast'), (2, 'object')):
        y = gt(os.path.join(base, r[k])); q = p[ch] > .5
        iou[ch][0] += (q & y).sum(); iou[ch][1] += (q | y).sum()
print(f'cast/attached test: cast-shadow IoU {iou[1][0] / iou[1][1]:.2f}, caster-object IoU {iou[2][0] / iou[2][1]:.2f}')
