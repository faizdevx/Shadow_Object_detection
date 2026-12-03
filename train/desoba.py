"""Second source of real caster labels: DESOBAv2 (28,573 hand-sized object + shadow pairs in outdoor photos).

Its masks say which object casts which shadow but not what the object is, so a COCO-trained Mask R-CNN (run here only,
never shipped) names it. Each shadow is stored twice, like train/pseudo.py: as photographed, and with the caster
painted out.

python train/desoba.py      # data/desobav2/DESOBAv2_512.zip -> data/caster_desoba.npz
"""
import collections, os, sys, zipfile
import cv2, numpy as np, torch, torchvision
sys.path.insert(0, os.path.dirname(__file__))
from caster import crop

ZIP, ROOT, OUT = 'data/desobav2/DESOBAv2_512.zip', 'DESOBAv2_512/', 'data/caster_desoba.npz'


def rider(obj, masks, lab, names):
    """The object outline holds rider and bike together: call it by the bike, whichever of the two matches better."""
    for m, l in zip(masks, lab):
        if names[l] in ('motorcycle', 'bicycle'):
            i = (m & obj).sum()
            if i > .25 * obj.sum() and i > .75 * m.sum(): return names[l]
    return ''


def main():
    z = zipfile.ZipFile(ZIP)
    rd = lambda d, n, f: cv2.imdecode(np.frombuffer(z.read(f'{ROOT}{d}/{n}'), np.uint8), f)
    w = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    det = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=w).cuda().eval()
    names = w.meta['categories']
    by = collections.defaultdict(list)
    for n in z.namelist():
        if '/shadow_imgs/' in n and n.endswith('.jpg'): by[n.split('/')[-1].split('_')[0]].append(n.split('/')[-1])
    test = set(z.read(ROOT + 'TestLabel.txt').decode().split())
    X, NAME, SCORE, IOU, SRC, FILE, TEST = [], [], [], [], [], [], []
    k = np.ones((9, 9), np.uint8); seen = 0
    for g, (photo, files) in enumerate(sorted(by.items(), key=lambda t: int(t[0]))[:int(os.environ.get('LIMIT', 10**9))]):
        img = cv2.cvtColor(rd('shadow_imgs', files[0], 1), cv2.COLOR_BGR2RGB)
        with torch.no_grad(), torch.autocast('cuda', torch.float16):
            o = det([torch.from_numpy(img).permute(2, 0, 1).float().cuda() / 255])[0]
        keep = o['scores'] > .4
        masks = (o['masks'][keep, 0] > .5).cpu().numpy(); lab = o['labels'][keep].tolist(); sc = o['scores'][keep].float().cpu().numpy()
        for f in sorted(files):
            seen += 1
            obj, sh = rd('object_masks', f, 0) > 127, rd('shadow_masks', f, 0) > 127
            sh &= ~obj
            # the app only reports shadow blobs of a few cells of its 64 x 64 map
            coarse = cv2.resize(cv2.resize(sh.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA), sh.shape[::-1]) > .5
            if sh.mean() < .002 or not coarse.any() or not obj.any(): continue
            iou = [(m & obj).sum() / (m | obj).sum() for m in masks]
            b = int(np.argmax(iou)) if iou else -1
            hid = cv2.inpaint(img, cv2.dilate(obj.astype(np.uint8), k), 5, cv2.INPAINT_TELEA)
            for im in (img, hid):
                a, m = crop(im, coarse); X.append(np.concatenate([a, m[..., None] * 255], -1))
            NAME.append(rider(obj, masks, lab, names) or (names[lab[b]] if b >= 0 and iou[b] > .5 else '')); SCORE.append(max(sc[b] if b >= 0 else 0, .61 if NAME[-1] in ('motorcycle', 'bicycle') else 0))
            IOU.append(iou[b] if b >= 0 else 0); SRC.append(int(photo)); FILE.append(f); TEST.append(f in test)
        if g % 1000 == 0: print(g, '/', len(by), 'seen', seen, 'kept', len(NAME), collections.Counter(NAME).most_common(12), flush=True)
    np.savez(OUT, x=np.array(X, np.uint8), name=np.array(NAME), score=np.array(SCORE), iou=np.array(IOU), src=np.array(SRC),
             fname=np.array(FILE), test=np.array(TEST))
    print('seen', seen, 'kept', len(NAME), collections.Counter(NAME))


if __name__ == '__main__':
    main()
