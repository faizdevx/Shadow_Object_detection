"""Real training data for the caster model: shadows from the shadow datasets, labelled by what touches them.

A COCO-trained Mask R-CNN (torchvision, run here only, never shipped) finds the objects in each training photo.
A shadow blob that touches exactly one kind of object gets that object's class. Each sample is stored twice:
as photographed, and with the caster painted out (cv2.inpaint), which is the case the app is for.

python train/pseudo.py      # -> data/caster_real.npz
"""
import os, sys
import cv2, numpy as np, torch, torchvision
sys.path.insert(0, os.path.dirname(__file__))
from caster import GROUP, KINDS, P, SKIP, crop
from train import pairs, shrink_item

OUT = 'data/caster_real.npz'


def main():
    w = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    det = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=w).cuda().eval()
    names = w.meta['categories']
    items = [shrink_item(i) for i in pairs('data')]
    X, Y, SRC = [], [], []
    k = np.ones((9, 9), np.uint8)  # "touching" tolerance, ~2.5% of the 358 px cache image
    for n, (im_p, sh_p, ca_p, _) in enumerate(items):
        img = cv2.cvtColor(cv2.imread(im_p), cv2.COLOR_BGR2RGB)
        shadow = cv2.imread(ca_p or sh_p, 0) > 127  # cast-shadow mask where the dataset has one
        with torch.no_grad():
            o = det([torch.from_numpy(img).permute(2, 0, 1).float().cuda() / 255])[0]
        keep = o['scores'] > .6
        masks = (o['masks'][keep, 0] > .5).cpu().numpy(); labels = [names[i] for i in o['labels'][keep].tolist()]
        if not len(masks): continue
        anyobj = masks.any(0)
        nc, cl, st, _ = cv2.connectedComponentsWithStats((shadow & ~anyobj).astype(np.uint8))  # object pixels are not its shadow
        for j in range(1, nc):
            if st[j, 4] < .004 * shadow.size: continue
            c = cl == j; ring = cv2.dilate(c.astype(np.uint8), k) > 0
            touch = sorted(((ring & m).sum(), lab, i) for i, (m, lab) in enumerate(zip(masks, labels)) if (ring & m).any())[::-1]
            if not touch: continue
            groups = {GROUP.get(lab, 5) if lab not in SKIP else -1 for _, lab, _ in touch[:2]}
            if len(groups) != 1 or -1 in groups: continue  # two kinds of caster touching, or one we don't classify
            g = groups.pop(); cas = masks[touch[0][2]]
            hid = cv2.inpaint(img, cv2.dilate(cas.astype(np.uint8), k), 5, cv2.INPAINT_TELEA)
            # the app's mask is blocky: 64x64 over the whole photo
            coarse = cv2.resize(cv2.resize(c.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA), c.shape[::-1]) > .5
            if not coarse.any(): continue
            for im in (img, hid):
                a, m = crop(im, coarse)
                X.append(np.concatenate([a, m[..., None] * 255], -1)); Y.append(g); SRC.append(n)
        if n % 500 == 0: print(n, '/', len(items), 'samples', len(Y), np.bincount(Y, minlength=len(KINDS)) if Y else '', flush=True)
    np.savez(OUT, x=np.array(X, np.uint8), y=np.array(Y), src=np.array(SRC))
    print('saved', len(Y), 'samples', {KINDS[i]: int(c) for i, c in enumerate(np.bincount(Y, minlength=len(KINDS)))})


if __name__ == '__main__':
    main()
