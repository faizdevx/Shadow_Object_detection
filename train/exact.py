"""Trains the shipped caster model: one net with exact names, whose broad KINDS are sums of them. Shadows that only have a
broad label (train/pseudo.py, synthetic) train the sum, DESOBAv2 shadows (train/desoba.py) train the exact name too.

python train/exact.py train    # -> train/caster.pt and app/assets/caster.onnx, ~25 min
python train/exact.py test     # both hand-labelled tests (bench/caster_real_*, bench/caster_desoba_labels.json)
python train/exact.py export
"""
import glob, importlib.util, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch, timm, torch.nn.functional as F, torch.nn as nn
from caster import DS, KINDS, NPZ, P, REAL, Flip, Net, aug, backgrounds, real_test

DESOBA, LABELS = 'data/caster_desoba.npz', 'bench/caster_desoba_labels.json'
DUP = [2447, 2624, 6330, 7071, 8525, 8771, 13470, 21391]  # DESOBA photos (near-)identical to ones in the other sets
# exact name -> (broad group, COCO names)
EX = [('Person', 0, ['person']), ('Car', 1, ['car']), ('Truck / bus', 1, ['truck', 'bus', 'train']),
      ('Motorbike', 2, ['motorcycle']), ('Bicycle', 2, ['bicycle']),
      ('Dog', 3, ['dog']), ('Bird', 3, ['bird']), ('Other animal', 3, ['horse', 'cat', 'cow', 'sheep', 'elephant', 'bear', 'zebra', 'giraffe']),
      ('Pole / sign', 4, ['traffic light', 'stop sign', 'parking meter', 'fire hydrant']),
      ('Bottle / cup', 5, ['bottle', 'cup', 'wine glass', 'vase']), ('Ball', 5, ['sports ball']),
      ('Chair / bench', 5, ['chair', 'bench']), ('Other', 5, None)]
G = np.array([e[1] for e in EX]); NE = len(EX)
OF = {n: i for i, e in enumerate(EX) for n in (e[2] or [])}
SKIPN = {''}  # unmatched: unknown object


def load_desoba():
    d = np.load(DESOBA); n = d['name']
    e = np.array([-1 if (x in SKIPN or s < .6) else OF.get(x, NE - 1) for x, s in zip(n, d['score'])])
    u = np.unique(d['src']); rs = np.random.RandomState(0); rs.shuffle(u)
    t = np.union1d(u[:len(u) // 10], np.unique(d['src'][d['test']])); v = np.setdiff1d(u[len(u) // 10:len(u) // 5], t)
    part = np.where(np.isin(d['src'], t), 2, np.where(np.isin(d['src'], v), 1, 0))  # 0 train, 1 val, 2 test
    part[np.isin(d['src'], DUP)] = -1
    return d, e, part


def synthetic(n=9000):
    d = np.load(NPZ, allow_pickle=True); sils, cls, val = d['sils'], d['cls'], d['val']
    ds = DS(sils, [[i for i in range(len(sils)) if cls[i] == k and not val[i]] for k in range(6)], backgrounds(), n)
    b = [(x.byte().permute(0, 2, 3, 1).numpy(), y.numpy()) for x, y in torch.utils.data.DataLoader(ds, 50, num_workers=6)]
    return dict(x=np.concatenate([x for x, _ in b]), y=np.concatenate([y for _, y in b]))


def load_real():
    from train import pairs
    r = np.load(REAL); ps = pairs('data')
    grp = np.array([os.path.dirname(ps[s][0]) if ('visha' in ps[s][0] or 'cvsd' in ps[s][0]) else str(s) for s in r['src']])
    g = np.unique(grp); hold = np.isin(grp, np.random.RandomState(0).choice(g, len(g) // 7, replace=False))
    return r['x'], r['y'], hold


class Wide(nn.Module):
    def __init__(s, pre=True):
        super().__init__(); s.n = Net(False)
        s.n.m = timm.create_model('efficientnet_b0', pretrained=pre, num_classes=NE, in_chans=4, drop_path_rate=.2, drop_rate=.3)
    def forward(s, x): return s.n(x)


def broad(p): return torch.stack([p[:, G == k].sum(1) for k in range(6)], 1)


@torch.no_grad()
def predict(m, x, bs=256):
    out = []
    for b in x.split(bs):
        b = b.cuda().permute(0, 3, 1, 2).float(); out.append(((m(b).softmax(1) + m(b.flip(3)).softmax(1)) / 2).float().cpu())
    return torch.cat(out).numpy()


def score(p, y, n):  # accuracy, balanced
    a = p.argmax(1); return (a == y).mean(), np.mean([(a[y == k] == k).mean() for k in range(n) if (y == k).sum() >= 5])


class Ship(nn.Module):
    """crop -> probabilities, mirror-averaged: the 6 broad KINDS, then the exact names."""
    def __init__(s, net): super().__init__(); s.f = Flip(net); s.register_buffer('g', torch.tensor(np.eye(6)[G], dtype=torch.float32))
    def forward(s, x): p = s.f(x).exp(); return torch.cat([p @ s.g, p], 1)


def load(): n = Wide(False); n.load_state_dict(torch.load('train/caster.pt', map_location='cpu')); return n.eval()


def export():
    m = Ship(load()).eval()
    torch.onnx.export(m, torch.zeros(1, 4, P, P), 'app/assets/caster.onnx', input_names=['crop'], output_names=['prob'], opset_version=17, dynamo=False)
    print('-> app/assets/caster.onnx', [e[0] for e in EX])


def test():
    net = load()
    sp = importlib.util.spec_from_file_location('lab', 'bench/caster_real_labels.py'); lab = importlib.util.module_from_spec(sp); sp.loader.exec_module(lab)
    base = os.path.dirname(glob.glob('data/castattached/**/Three_test_data.csv', recursive=True)[0])
    m = Ship(net).eval(); real_test(lambda x: m(x)[:, :6].log(), json.load(open('bench/caster_real_items.json')), lab.L, base)
    L = json.load(open(LABELS)); d = np.load(DESOBA); ix = {str(f): i for i, f in enumerate(d['fname'])}; X = d['x']
    I = np.array([ix[f] for f in L]); y = np.array([[e[0] for e in EX].index(v) for v in L.values()]); net.cuda()
    for nm, o in (('as photographed', 0), ('caster painted out', 1)):
        p = predict(net, torch.from_numpy(X[2 * I + o])); b = np.stack([p[:, G == k].sum(1) for k in range(6)], 1)
        print(f'DESOBA, {nm}: broad {(b.argmax(1) == G[y]).mean():.0%}, exact {(p.argmax(1) == y).mean():.0%} |', {KINDS[k]: f'{(b[G[y] == k].argmax(1) == k).mean():.0%} of {(G[y] == k).sum()}' for k in range(6)})


def main():
    ep = int(os.environ.get('EPOCHS', 14))
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    X, Y, hold = load_real(); d, e, part = load_desoba(); DX = d['x']
    tr = np.where((part == 0) & (e >= 0))[0]; va = np.where((part == 1) & (e >= 0))[0]
    s = synthetic()
    tx = np.concatenate([X[~hold], s['x'], DX[2 * tr], DX[2 * tr + 1]])
    yb = np.concatenate([Y[~hold], s['y'], G[e[tr]], G[e[tr]]]); ye = np.concatenate([np.full((~hold).sum() + len(s['y']), -1), e[tr], e[tr]])
    ca = np.bincount(Y[~hold], minlength=6).astype(float); ce = np.bincount(e[tr], minlength=NE).astype(float)
    print('train exact', dict(zip([x[0] for x in EX], ce.astype(int).tolist())), 'val', np.bincount(e[va], minlength=NE), flush=True)
    wr = 1 / np.maximum(ca[Y[~hold]], 1)  # sqrt-ish balance for the skewed exact names
    we = 1 / np.maximum(ce[e[tr]], 1) ** .75
    share = dict(real=.4, syn=.15, des=.45)
    w = np.concatenate([share['real'] * wr / wr.sum(), np.full(len(s['y']), share['syn'] / len(s['y'])), share['des'] / 2 * we / we.sum(), share['des'] / 2 * we / we.sum()])
    tx, yb, ye, w = torch.from_numpy(tx), torch.from_numpy(yb).cuda(), torch.from_numpy(ye).cuda(), torch.from_numpy(w)
    s = None
    vh = (np.arange(len(X)) % 2 == 1) & hold; vx, vy = torch.from_numpy(X[vh]), Y[vh]
    dx, dy = torch.from_numpy(DX[2 * va + 1]), e[va]; X = DX = None
    net = Wide().cuda(); ema = timm.utils.ModelEmaV2(net, .998); n = 48000 // 64; lr = 1e-3
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=ep * n)
    sca = torch.amp.GradScaler('cuda'); best = 0; t0 = time.time(); gm = torch.tensor(np.eye(6)[G].T, dtype=torch.float32).cuda()
    for ei in range(ep):
        net.train(); idx = torch.multinomial(w, n * 64, True)
        for i in range(n):
            j = idx[i * 64:i * 64 + 64]; x = tx[j].cuda(non_blocking=True)
            if random.random() < .5:  # DESOBA photos are squashed square: vary the aspect
                a = random.uniform(.7, 1.4); q = x.permute(0, 3, 1, 2).float(); th = torch.eye(2, 3).cuda()
                if a > 1: th[0, 0] = 1 / a
                else: th[1, 1] = a
                x = F.grid_sample(q, F.affine_grid(th[None].repeat(len(q), 1, 1), q.shape, align_corners=False), padding_mode='reflection', align_corners=False).permute(0, 2, 3, 1)
            with torch.autocast('cuda', torch.float16): o = net(aug(x))
            lp = o.float().log_softmax(1); j = j.cuda(); b, f = yb[j], ye[j]
            lb = torch.logsumexp(lp[:, None] + (gm[None] + 1e-9).log(), 2)
            sm = lambda l, t, k: -(.9 * l.gather(1, t[:, None])[:, 0] + .1 * l.mean(1))
            lossb = sm(lb, b, 6); has = f >= 0
            loss = lossb.mean() + (sm(lp, f.clamp(min=0), NE) * has).sum() / len(f)
            opt.zero_grad(); sca.scale(loss).backward(); sca.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 5)
            sca.step(opt); sca.update(); sch.step(); ema.update(net)
        if ei % 3 and ei < ep - 7: continue
        m = ema.module.eval(); pv, pd = predict(m, vx), predict(m, dx)
        bp = lambda p: np.stack([p[:, G == k].sum(1) for k in range(6)], 1)
        r, rb = score(bp(pv), vy, 6); db, dbb = score(bp(pd), G[dy], 6); de, deb = score(pd, dy, NE)
        sc = r + rb + .5 * (db + dbb) + .5 * (de + deb)
        print(f'epoch {ei} loss {loss.item():.2f} | real val {r:.3f}/{rb:.3f} | desoba broad {db:.3f}/{dbb:.3f} exact {de:.3f}/{deb:.3f} | t {time.time()-t0:.0f}', flush=True)
        if sc > best: best = sc; torch.save(m.state_dict(), 'train/caster.pt')
    export()


if __name__ == '__main__': {'train': main, 'test': test, 'export': export}[sys.argv[1]]()
