"""Tiny software rasteriser for previewing D3DMesh55 heads (no GPU, no windows).

    python render.py MESH OUT.png [--hide MAT[,MAT]] [--tex TEX.png] [--views side,front,back,top]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d3dmesh55 import D3DMesh55  # noqa: E402

COLORS = [(230, 80, 80), (150, 100, 50), (240, 200, 150), (80, 160, 240), (120, 220, 120),
          (200, 120, 220), (220, 220, 80)]


def rot(view):
    # model: x lateral, y up, z forward (face looks +z)
    a = {"front": 0, "side": 90, "back": 180, "side2": -90, "q": 35, "q2": 145}.get(view)
    if view.startswith("yaw"):
        a = float(view[3:])
    if view == "top":
        return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    t = np.radians(a)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])


def render(pos, tris, cols, view, size=420, uv=None, tex=None, center=None, scale=None):
    R = rot(view)
    p = pos @ R.T
    xy = p[:, :2]
    img = np.full((size, size, 3), 40, np.uint8)
    zb = np.full((size, size), -1e9)
    if center is None:
        center = (xy.min(0) + xy.max(0)) / 2
        scale = 0.9 * size / (xy.max(0) - xy.min(0)).max()
    sx = (xy[:, 0] - center[0]) * scale + size / 2
    sy = size / 2 - (xy[:, 1] - center[1]) * scale
    z = p[:, 2]
    light = np.array([0.3, 0.5, 0.8]); light /= np.linalg.norm(light)
    for k, (a, b, c) in enumerate(tris):
        n = np.cross(p[b] - p[a], p[c] - p[a])
        ln = np.linalg.norm(n)
        if ln == 0:
            continue
        n /= ln
        shade = 0.35 + 0.65 * abs(n @ light)
        xs = np.array([sx[a], sx[b], sx[c]]); ys = np.array([sy[a], sy[b], sy[c]])
        x0, x1 = int(max(xs.min(), 0)), int(min(xs.max() + 1, size))
        y0, y1 = int(max(ys.min(), 0)), int(min(ys.max() + 1, size))
        if x0 >= x1 or y0 >= y1:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-12:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        w2 = 1 - w0 - w1
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any():
            continue
        zz = w0 * z[a] + w1 * z[b] + w2 * z[c]
        sub = zb[y0:y1, x0:x1]
        m &= zz > sub
        sub[m] = zz[m]
        if tex is not None and uv is not None:
            u = w0 * uv[a, 0] + w1 * uv[b, 0] + w2 * uv[c, 0]
            v = w0 * uv[a, 1] + w1 * uv[b, 1] + w2 * uv[c, 1]
            th, tw = tex.shape[:2]
            tx = np.clip((u * tw).astype(int), 0, tw - 1); ty = np.clip((v * th).astype(int), 0, th - 1)
            col = tex[ty, tx, :3] * (0.55 + 0.45 * shade)
            img[y0:y1, x0:x1][m] = col[m].astype(np.uint8)
        else:
            img[y0:y1, x0:x1][m] = (np.array(cols[k]) * shade).astype(np.uint8)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--hide", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--tex")
    ap.add_argument("--views", default="side,front,back,top")
    ap.add_argument("--size", type=int, default=420)
    a = ap.parse_args()
    m = D3DMesh55(Path(a.mesh).read_bytes())
    pos, uv = m.positions(), m.uvs()
    hide = {int(x) for x in a.hide.split(",") if x}
    only = {int(x) for x in a.only.split(",") if x}
    tris, cols = [], []
    for b in m.batches:
        if b["mat"] in hide or (only and b["mat"] not in only):
            continue
        t = m.batch_tris(b)
        tris.append(t); cols += [COLORS[b["mat"] % len(COLORS)]] * len(t)
    tris = np.concatenate(tris)
    tex = np.asarray(Image.open(a.tex).convert("RGB")) if a.tex else None
    # common framing from the full mesh so views line up between renders
    allv = pos
    imgs = []
    for v in a.views.split(","):
        R = rot(v); xy = (allv @ R.T)[:, :2]
        c = (xy.min(0) + xy.max(0)) / 2; s = 0.9 * a.size / (xy.max(0) - xy.min(0)).max()
        imgs.append(render(pos, tris, cols, v, a.size, uv, tex, c, s))
    Image.fromarray(np.concatenate(imgs, 1)).save(a.out)


if __name__ == "__main__":
    main()
