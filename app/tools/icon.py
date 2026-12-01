"""Draws the app icon: a person's shadow stretching out from behind a wall, with a coral alert dot.
python app/tools/icon.py   ->  app/res/mipmap/icon.png (192 px) and docs/logo.png (512 px)
"""
import cv2, numpy as np

S = 2048  # drawn large, then shrunk, for smooth edges


def person(cx, cy, h):
    """Standing figure as a mask: head, body, legs. (cx, cy) is the feet."""
    m = np.zeros((S, S), np.uint8)
    w = h * .23
    cv2.circle(m, (int(cx), int(cy - h * .88)), int(h * .11), 255, -1, cv2.LINE_AA)               # head
    cv2.ellipse(m, (int(cx), int(cy - h * .56)), (int(w * .62), int(h * .22)), 0, 0, 360, 255, -1, cv2.LINE_AA)  # body
    for side in (-1, 1):                                                                          # legs, mid-stride
        cv2.line(m, (int(cx), int(cy - h * .4)), (int(cx + side * w * .55), int(cy)), 255, int(w * .42), cv2.LINE_AA)
    for side in (-1, 1):                                                                          # arms
        cv2.line(m, (int(cx), int(cy - h * .7)), (int(cx + side * w * .75), int(cy - h * .42)), 255, int(w * .26), cv2.LINE_AA)
    return m


img = np.zeros((S, S, 4), np.float32)
yy, xx = np.mgrid[0:S, 0:S]
disk = ((xx - S / 2) ** 2 + (yy - S / 2) ** 2 <= (S / 2 - 8) ** 2).astype(np.float32)
disk = cv2.GaussianBlur(disk, (0, 0), 3)
top, bottom = np.array([0x22, 0x1D, 0x19]), np.array([0x11, 0x0E, 0x0D])  # BGR, dark slate to near-black
grad = (yy / S)[..., None]
img[..., :3] = top * (1 - grad) + bottom * grad

# the shadow: the figure laid flat on the ground, stretched away from a low sun, soft-edged
fig = person(S * .5, S * .5, S * .37).astype(np.float32) / 255
foot = np.float32([S * .5, S * .5])
d = np.float32([.93, .37]); n = np.float32([-.37, .93])   # the shadow's length runs along d, its width along n
A = np.zeros((2, 3), np.float32)
A[:, 0] = n * .75          # figure's width, a little foreshortened on the ground
A[:, 1] = -d * 1.05        # figure's height becomes the shadow's length
A[:, 2] = np.float32([S * .41, S * .64]) - A[:, :2] @ foot
shadow = cv2.warpAffine(fig, A, (S, S))
shadow = cv2.GaussianBlur(shadow, (0, 0), 7)
blue = np.array([0xFF, 0xA2, 0x7A], np.float32)  # #7AA2FF in BGR
img[..., :3] = img[..., :3] * (1 - shadow[..., None] * .95) + blue * shadow[..., None] * .95

# the wall the person is hiding behind: a tall slab, its base where the shadow starts
x0, x1, y0, y1 = int(S * .22), int(S * .42), int(S * .22), int(S * .66)
slab = np.zeros((S, S), np.float32)
cv2.rectangle(slab, (x0, y0), (x1, y1), 1, -1)
cv2.rectangle(slab, (x0, y0), (x1, y1), 1, int(S * .03), cv2.LINE_AA)
slab = cv2.GaussianBlur(slab, (0, 0), 2)
wall = np.array([0x4A, 0x40, 0x3A], np.float32)
edge = np.array([0x66, 0x5A, 0x52], np.float32)
img[..., :3] = img[..., :3] * (1 - slab[..., None]) + wall * slab[..., None]
lit = np.zeros((S, S), np.float32); cv2.rectangle(lit, (x0, y0), (x0 + int(S * .025), y1), 1, -1)  # lit left edge
lit = cv2.GaussianBlur(lit, (0, 0), 2) * slab
img[..., :3] = img[..., :3] * (1 - lit[..., None]) + edge * lit[..., None]

# alert dot: someone is there
dot = np.zeros((S, S), np.float32)
cv2.circle(dot, (int(S * .7), int(S * .31)), int(S * .075), 1, -1, cv2.LINE_AA)
coral = np.array([0x5A, 0x6B, 0xFF], np.float32)
img[..., :3] = img[..., :3] * (1 - dot[..., None]) + coral * dot[..., None]
ring = np.zeros((S, S), np.float32)
cv2.circle(ring, (int(S * .7), int(S * .31)), int(S * .115), 1, int(S * .014), cv2.LINE_AA)
img[..., :3] = img[..., :3] * (1 - ring[..., None] * .45) + coral * ring[..., None] * .45

img[..., 3] = disk * 255
img[..., :3] *= disk[..., None]
out = np.clip(img, 0, 255).astype(np.uint8)
cv2.imwrite('app/res/mipmap/icon.png', cv2.resize(out, (192, 192), interpolation=cv2.INTER_AREA))
cv2.imwrite('docs/logo.png', cv2.resize(out, (512, 512), interpolation=cv2.INTER_AREA))
print('icon written')
