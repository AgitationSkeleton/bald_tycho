"""Turn Tycho's hair into a bald scalp by editing sk20_tycho_head.d3dmesh in place.

Vertex and index counts stay the same; only vertex attributes and two batch material
indices change, so the file layout (and every offset/size in it) is untouched.

  * hair-shell vertices (material group 1, minus the two eyebrow pieces) are projected
    onto a smooth dome; near the face's open rim the dome is bent to meet the rim exactly
  * their normals (both normal streams) become the dome normals, blended into the face's
    normals at the rim
  * their UVs point at a flat skin texel of sk20_tychoA
  * all weights on hair bones (scalp, forehead rim, eyebrows) move to the Head bone
  * the two hair batches switch to the face's material (same texture, skin light ramp)

    python make_bald.py ORIG.d3dmesh OUT.d3dmesh
"""
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d3dmesh55 import D3DMesh55  # noqa: E402

# Dome: front-most point sits on the forehead's top edge (0, 1.85, 0.238) with a vertical
# tangent, so forehead and scalp join smoothly. Separate upper/lower vertical radii.
DOME = dict(cx=0.0, cy=1.85, cz=0.064, rx=0.128, rz=0.174, rz_back=0.164, ry_up=0.130, ry_down=0.202)
SKIN_UV = (0.522, 0.211)          # flat skin texel in sk20_tychoA (and _varB)
HAIR_GROUP, FACE_GROUP = 1, 2     # batch material-group indices
HEAD_BONE = 4                     # palette index of "Head"
HAIR_BONES = {5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21}  # tycho_hair* + spike tips


def dome_project(p, d=DOME):
    c = np.array([d["cx"], d["cy"], d["cz"]])
    v = p - c
    ry = np.where(v[:, 1] > 0, d["ry_up"], d["ry_down"])
    rz = np.where(v[:, 2] > 0, d["rz"], d["rz_back"])
    t = 1.0 / np.sqrt((v[:, 0] / d["rx"]) ** 2 + (v[:, 1] / ry) ** 2 + (v[:, 2] / rz) ** 2)
    q = v * t[:, None]
    n = np.stack([q[:, 0] / d["rx"] ** 2, q[:, 1] / ry ** 2, q[:, 2] / rz ** 2], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return q + c, n


def welded_ids(p, tol=1e-4):
    key = np.round(p / tol).astype(np.int64)
    _, wid = np.unique(key, axis=0, return_inverse=True)
    return wid.ravel()


def components(tris, wid):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in wid[tris]:
        ra = find(a)
        parent[find(b)] = ra
        parent[find(c)] = ra
    return np.array([find(w) for w in wid[tris[:, 0]]])


def boundary_loops(tris, wid):
    count = defaultdict(int)
    for a, b, c in wid[tris]:
        for e in ((a, b), (b, c), (c, a)):
            count[(min(e), max(e))] += 1
    adj = defaultdict(list)
    for (a, b), n in count.items():
        if n == 1:
            adj[a].append(b)
            adj[b].append(a)
    seen, loops = set(), []
    for s in adj:
        if s in seen:
            continue
        loop, stack = [], [s]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            loop.append(x)
            stack.extend(adj[x])
        loops.append(loop)
    return loops


def unpack_weights(raw):
    w2 = ((raw & 0x3FF) / 1023.0) / 8.0 + (raw >> 30) / 8.0
    w3 = (((raw >> 10) & 0x3FF) / 1023.0) / 3.0
    w4 = (((raw >> 20) & 0x3FF) / 1023.0) / 4.0
    return np.stack([1.0 - w2 - w3 - w4, w2, w3, w4], 1)


def pack_weight(w):
    """w: four weights sorted descending, summing to 1."""
    w2, w3, w4 = w[1], min(w[2], 1 / 3), min(w[3], 0.25)
    top = min(int(w2 * 8.0 + 1e-9), 3)
    low = int(round(min(max((w2 - top / 8.0) * 8.0, 0.0), 1.0) * 1023))
    return (top << 30) | (int(round(w4 * 4 * 1023)) << 20) | (int(round(w3 * 3 * 1023)) << 10) | low


def make_bald(src, report=print):
    m = D3DMesh55(src)
    d = m.data
    nv = m.nverts
    pos = m.positions()
    wid = welded_ids(pos)

    def mat_tris(g):
        return np.concatenate([m.batch_tris(b) for b in m.batches if b["mat"] == g])

    hair_t = mat_tris(HAIR_GROUP)
    face_t = mat_tris(FACE_GROUP)
    comp = components(hair_t, wid)
    ids, cnt = np.unique(comp, return_counts=True)
    shell = ids[np.argmax(cnt)]
    hair_v = np.unique(hair_t[comp == shell])
    brow_v = np.setdiff1d(np.unique(hair_t), hair_v)
    report(f"hair shell: {len(hair_v)} verts / {cnt.max()} tris; eyebrows kept: {len(brow_v)} verts")

    # --- face rim (outer open boundary of the face shell, eyebrow holes excluded) ---------
    rep = {}
    for i, w in enumerate(wid):
        rep.setdefault(w, i)
    loops = boundary_loops(face_t, wid)
    rim = []
    for loop in loops:
        lp = pos[[rep[w] for w in loop]]
        # eyebrow holes: small loops on the front of the forehead
        is_hole = lp[:, 2].min() > 0.15 and len(loop) < 80
        # bottom of the neck stub: everything below the jaw line
        is_neck = lp[:, 1].max() < 1.6
        report(f"face boundary loop: {len(loop)} verts, y {lp[:,1].min():.3f}-{lp[:,1].max():.3f}, "
               f"z {lp[:,2].min():.3f}-{lp[:,2].max():.3f}" + (" (eyebrow hole)" if is_hole else "")
               + (" (neck)" if is_neck else ""))
        if not is_hole and not is_neck:
            rim.extend(rep[w] for w in loop)
    rim = np.array(rim)
    # Relax on the welded surface, so split UV vertices never pull apart.
    ids, first, inv = np.unique(wid[hair_v], return_index=True, return_inverse=True)
    tri = np.searchsorted(ids, wid[hair_t[comp == shell]])
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    i, j = np.unique(np.vstack([edges, edges[:, ::-1]]), axis=0).T
    degree = np.bincount(i)[:, None]

    def average(x):
        return np.stack([np.bincount(i, weights=a[j]) for a in x.T], 1) / degree

    orig = pos[hair_v[first]]
    fixed = np.isin(ids, wid[rim])
    q = orig.copy()
    # Longer edges pull harder to prevent the former spike tips
    # collapsing below the 16-bit position resolution.
    for step in range(1800):
        if step < 950:
            q = .25 * q + .75 * average(q)
        else:
            delta = q[j] - q[i]
            length = np.linalg.norm(delta, axis=1)
            q += .38 * np.stack([np.bincount(i, weights=x * length)
                                 for x in delta.T], 1) / np.maximum(
                                     np.bincount(i, weights=length)[:, None], 1e-10)
        target, _ = dome_project(q)
        # Ease out the shape constraint around the ears and into the nape.
        strength = np.clip((q[:, 1:2] - 1.68) / .15, 0, 1)
        strength = strength**2 * (3 - 2 * strength)
        q += strength * (target - q)
        q[fixed] = orig[fixed]
    hp = q[inv.ravel()]

    # Area-weighted normals, shared across the old hair seams.
    a, b, c = q[tri].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    if np.sum(normals * (a - [0, 1.85, .064])) < 0:
        normals *= -1
    n = np.zeros_like(q)
    for idx in tri.T:
        np.add.at(n, idx, normals)
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    n = unit(n)
    nbuf = []
    for buf in (3, 4):
        raw = np.frombuffer(d[m.vbuf_off[buf]:m.vbuf_off[buf] + 4 * nv], dtype=np.int8).reshape(-1, 4)
        nbuf.append(raw)
    face = np.unique(face_t)
    order = face[np.argsort(wid[face])]
    match = order[np.searchsorted(wid[order], ids[fixed])]
    for _ in range(4):
        n = unit(n + average(n))
        n[fixed] = unit(nbuf[0][match, :3].astype(float))
    # Use the smooth surface normal over the crown, even on tiny facets.
    _, analytic = dome_project(q)
    blend = np.clip((q[:, 1:2] - 1.78) / .09, 0, 1)
    blend[fixed] = 0
    newn = unit(n * (1 - blend) + analytic * blend)[inv.ravel()]

    # The former sideburn tips have a sculpted crease on BOTH sides of
    # the material boundary. Relax a small welded patch across that seam.
    surface = np.vstack((face_t, hair_t[comp == shell]))
    vertices = np.unique(surface)
    keys, representative, local = np.unique(wid[vertices], return_index=True, return_inverse=True)
    local = local.ravel()
    faces = np.searchsorted(keys, wid[surface])
    points = pos.copy()
    points[hair_v] = hp
    patch = points[vertices[representative]].copy()
    x, y, z = patch.T.copy()
    radius = np.sqrt(((y - 1.627) / .048)**2 + ((z - .092) / .058)**2)
    fade = np.clip((1 - radius) * 3, 0, 1) * np.clip((abs(x) - .071) / .009, 0, 1)
    fade *= np.clip((.104 - abs(x)) / .01, 0, 1)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    i, j = np.unique(np.vstack([edges, edges[:, ::-1]]), axis=0).T
    degree = np.bincount(i)[:, None]
    for _ in range(12):
        step = average(patch) - patch
        # Mostly smooth outward depth, preserving the jaw rig layout.
        patch += fade[:, None] * step * [.48, .065, .065]
    # Unfold the hooked ends of the old sideburn in side projection.
    local_faces = faces[(fade[faces] > .15).all(1)]
    sign = np.sign(x[local_faces[:, 0]])
    for _ in range(120):
        a, b, c = patch[local_faces, 1:].transpose(1, 0, 2)
        area = sign * ((b-a)[:, 0]*(c-a)[:, 1] - (b-a)[:, 1]*(c-a)[:, 0])
        bad = area < 1e-6
        if not bad.any():
            break
        grad = np.stack([b-c, c-a, a-b], 1)[bad, :, ::-1] * [1, -1]
        scale = sign[bad] * (1.2e-6 - area[bad]) / np.maximum(
            (grad**2).sum((1, 2)), 1e-12)
        np.add.at(patch[:, 1:], local_faces[bad], .4 * grad * scale[:, None, None])
    selected = fade[local] > 0
    cheek = vertices[selected]
    points[cheek] = patch[local[selected]]
    edited = np.union1d(hair_v, cheek)
    hp = points[edited]
    # Smooth normals across the old crease while retaining the two
    # original normal layers outside the patch.
    a, b, c = patch[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    smooth = np.zeros_like(patch)
    for corner in faces.T:
        np.add.at(smooth, corner, cross)
    smooth = unit(smooth)
    for _ in range(4):
        smooth = unit(smooth + average(smooth))
    target = smooth[local[selected]]
    assert np.all(target[:, 0] * points[cheek, 0] > 0)

    # --- write positions (u16 x4 against the global bounds; 4th component kept) -----------
    mn, mx = m.bounds()
    if (hp < mn - 1e-6).any() or (hp > mx + 1e-6).any():
        raise ValueError("dome leaves the mesh bounds")
    pbuf = np.frombuffer(d[m.vbuf_off[0]:m.vbuf_off[0] + 8 * nv], dtype="<u2").reshape(-1, 4).copy()
    pbuf[edited, :3] = np.clip(np.round((hp - mn) / (mx - mn) * 65535), 0, 65535).astype(np.uint16)
    d[m.vbuf_off[0]:m.vbuf_off[0] + 8 * nv] = pbuf.tobytes()

    for buf, raw in zip((3, 4), nbuf):
        raw = raw.copy()
        raw[hair_v, :3] = np.clip(np.round(newn * 127), -127, 127).astype(np.int8)
        amount = fade[local[selected], None]
        blended = unit(raw[cheek, :3] * (1 - amount) + target * 127 * amount)
        raw[cheek, :3] = np.rint(blended * 127).astype(np.int8)
        d[m.vbuf_off[buf]:m.vbuf_off[buf] + 4 * nv] = raw.tobytes()

    # --- UVs -------------------------------------------------------------------------------
    mu, mv_, su, sv = m.uv_clamp()
    uq = (int(round((SKIN_UV[0] - su) / mu * 65535)), int(round((SKIN_UV[1] - sv) / mv_ * 65535)))
    ubuf = np.frombuffer(d[m.vbuf_off[6]:m.vbuf_off[6] + 4 * nv], dtype="<u2").reshape(-1, 2).copy()
    # Move the lower edge of the old sideburn away from its ink in
    # the detail alpha. Leave the actual lips and ears untouched.
    side = np.intersect1d(cheek, face)
    uv = m.uvs()[side]
    ink = (uv[:, 0] > .587) & (uv[:, 0] < .609) & (abs(uv[:, 1] - .236) > .094) & (abs(uv[:, 1] - .236) < .19)
    ubuf[side[ink], 0] = round((.585 - su) / mu * 65535)
    ubuf[hair_v] = uq
    d[m.vbuf_off[6]:m.vbuf_off[6] + 4 * nv] = ubuf.tobytes()

    # --- weights: hair bones -> Head -------------------------------------------------------
    wraw = np.frombuffer(d[m.vbuf_off[1]:m.vbuf_off[1] + 4 * nv], dtype="<u4").copy()
    braw = np.frombuffer(d[m.vbuf_off[2]:m.vbuf_off[2] + 4 * nv], dtype=np.uint8).reshape(-1, 4).copy()
    W = unpack_weights(wraw)
    moved = 0
    # Every vertex loses its hair-bone influence (forehead rim and eyebrows included), so a
    # hair-bounce animation cannot open a crack between the scalp and the face.
    affected = [i for i in range(nv)
                if any(W[i, s] > 1e-4 and int(braw[i, s]) in HAIR_BONES for s in range(4))]
    for i in affected:
        acc = defaultdict(float)
        for s in range(4):
            if W[i, s] > 1e-4:
                b = int(braw[i, s])
                if b in HAIR_BONES:
                    b = HEAD_BONE
                    moved += 1
                acc[b] += W[i, s]
        items = sorted(acc.items(), key=lambda t: -t[1])[:4]
        tot = sum(x for _, x in items)
        items = [(b, x / tot) for b, x in items]
        while len(items) < 4:
            items.append((items[0][0], 0.0))
        braw[i] = [b for b, _ in items]
        wraw[i] = pack_weight([x for _, x in items])
    d[m.vbuf_off[1]:m.vbuf_off[1] + 4 * nv] = wraw.tobytes()
    d[m.vbuf_off[2]:m.vbuf_off[2] + 4 * nv] = braw.tobytes()
    report(f"moved {moved} hair-bone influences to Head")

    # --- batches: hair group -> face group (skin light ramp) -------------------------------
    for b in m.batches:
        if b["mat"] == HAIR_GROUP:
            struct.pack_into("<I", d, b["offset"] + 80, FACE_GROUP)
    return bytes(d)


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    src = Path(argv[0]).read_bytes()
    out = make_bald(src)
    assert len(out) == len(src)
    Path(argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(argv[1]).write_bytes(out)
    print("wrote", argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
