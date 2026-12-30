"""Minimal reader for Telltale D3DMesh version 55 (MSV6), as used by Poker Night at the
Inventory Remastered. Layout cross-checked against sassy-or-clement/d3dmesh-to-gltf.

Only what the bald-Tycho mod needs: header sections, the LOD0 batch table, the
buffer descriptors, the two index buffers and the position / UV streams.

    python d3dmesh55.py info  FILE
    python d3dmesh55.py obj   FILE OUTDIR      (one OBJ per batch, plus all.obj)
"""
import struct
import sys
from pathlib import Path

import numpy as np


class D3DMesh55:
    def __init__(self, data):
        self.data = bytearray(data)
        d = self.data
        magic, self.default_size, self.debug_size, self.async_size = struct.unpack_from("<4sIII", d)
        if magic != b"6VSM":
            raise ValueError("not an MSV6 file")
        (nclass,) = struct.unpack_from("<I", d, 16)
        self.body = 20 + 12 * nclass
        self.async_start = self.body + self.default_size + self.debug_size
        if self.async_start + self.async_size != len(d):
            raise ValueError("section sizes do not add up")
        self._find_descriptors()
        self._find_batches()

    # --- buffer descriptors -------------------------------------------------------------
    def _find_descriptors(self):
        d = self.data
        end = self.body + self.default_size
        # Search backwards for: faceBufCount(1..2) attrCount vbufCount, then attr entries
        # (5 u32), face buffers (5 u32: 0,0x10,?,count,2), vertex buffers (5 u32).
        for o in range(end - 20, self.body, -1):
            nf, na, nv = struct.unpack_from("<3I", d, o)
            if not (1 <= nf <= 2 and 1 <= na <= 16 and 1 <= nv <= 16):
                continue
            tail = o + 12 + 20 * (na + nf + nv)
            if tail != end:
                continue
            p = o + 12
            attrs = [struct.unpack_from("<5I", d, p + 20 * i) for i in range(na)]
            p += 20 * na
            fbufs = [struct.unpack_from("<5I", d, p + 20 * i) for i in range(nf)]
            p += 20 * nf
            vbufs = [struct.unpack_from("<5I", d, p + 20 * i) for i in range(nv)]
            size = sum(f[3] * f[4] for f in fbufs) + sum(v[3] * v[4] for v in vbufs)
            if size != self.async_size:
                continue
            self.attrs, self.fbufs, self.vbufs = attrs, fbufs, vbufs
            self.desc_offset = o
            break
        else:
            raise ValueError("buffer descriptors not found")
        pos = self.async_start
        self.fbuf_off = []
        for f in self.fbufs:
            self.fbuf_off.append(pos)
            pos += f[3] * f[4]
        self.vbuf_off = []
        for v in self.vbufs:
            self.vbuf_off.append(pos)
            pos += v[3] * v[4]
        self.nverts = self.vbufs[0][3]

    # --- batches ------------------------------------------------------------------------
    def _find_batches(self):
        """Find runs of 88-byte batch records (bbox, 0x14, sphere, flags, vmin, vmax,
        vstart, fstart, tris, fpcount, 8, -1, matgroup, 0)."""
        d = self.data
        ni = self.fbufs[0][3]
        runs = []
        o = self.body
        end = self.body + self.default_size - 88
        def ok(p):
            if struct.unpack_from("<I", d, p + 24)[0] != 0x14:
                return False
            vmin, vmax, vst, fst, tris, fpc, h2 = struct.unpack_from("<7I", d, p + 48)
            return (tris > 0 and fpc == 3 * tris and fst % 3 == 0 and fst + fpc <= ni
                    and vmin <= vmax < self.nverts and h2 == 8)
        while o < end:
            if ok(o):
                run = []
                while o < end and ok(o):
                    run.append(o)
                    o += 88
                runs.append(run)
            else:
                o += 1
        self.batch_runs = runs
        self.batches = [self.batch(p) for p in runs[0]]

    def batch(self, p):
        d = self.data
        bb = struct.unpack_from("<6f", d, p)
        vmin, vmax, vst, fst, tris, fpc = struct.unpack_from("<6I", d, p + 48)
        mat = struct.unpack_from("<I", d, p + 80)[0]
        return dict(offset=p, bbox=bb, vmin=vmin, vmax=vmax, vstart=vst, fstart=fst,
                    tris=tris, mat=mat)

    # --- streams ------------------------------------------------------------------------
    def bounds(self):
        """Global bbox (min, max) = union of the LOD0 batch boxes, located in the file."""
        bbs = np.array([b["bbox"] for b in self.batches], dtype=np.float32)
        mn, mx = bbs[:, :3].min(0), bbs[:, 3:].max(0)
        return mn, mx

    def stream(self, attr_type, layer=0):
        for t, fmt, lay, buf, off in self.attrs:
            if t == attr_type and lay == layer:
                v = self.vbufs[buf]
                start = self.vbuf_off[buf]
                return fmt, start, v[4], memoryview(self.data)[start:start + v[3] * v[4]]
        return None

    def positions(self):
        fmt, start, stride, mv = self.stream(0)
        if fmt != 0x1A or stride != 8:
            raise ValueError(f"unexpected position format {fmt:#x}/{stride}")
        q = np.frombuffer(mv, dtype="<u2").reshape(-1, 4)
        mn, mx = self.bounds()
        return q[:, :3] / 65535.0 * (mx - mn) + mn

    def uvs(self):
        r = self.stream(6)
        if r is None:
            return None
        fmt, start, stride, mv = r
        if fmt != 0x18 or stride != 4:
            raise ValueError(f"unexpected uv format {fmt:#x}/{stride}")
        q = np.frombuffer(mv, dtype="<u2").reshape(-1, 2).astype(np.float64)
        mu, mv_, su, sv = self.uv_clamp()
        return np.stack([q[:, 0] / 65535.0 * mu + su, q[:, 1] / 65535.0 * mv_ + sv], 1)

    def uv_clamp(self):
        """UV layer-0 clamp record: count=1, layer=0, u_mult, v_mult, u_start, v_start."""
        if not hasattr(self, "_uvc"):
            d = self.data
            for o in range(self.body, self.body + self.default_size - 24):
                n, l, a, b, c, e = struct.unpack_from("<II4f", d, o)
                if n == 1 and l == 0 and 0.01 < a < 8 and 0.01 < b < 8 and -4 < c < 4 and -4 < e < 4:
                    self._uvc = (a, b, c, e)
                    self.uvc_offset = o
                    break
            else:
                raise ValueError("uv clamp not found")
        return self._uvc

    def indices(self, which=0):
        f = self.fbufs[which]
        start = self.fbuf_off[which]
        return np.frombuffer(memoryview(self.data)[start:start + f[3] * 2], dtype="<u2")

    def batch_tris(self, b, which=0):
        idx = self.indices(which)
        t = idx[b["fstart"]:b["fstart"] + 3 * b["tris"]].reshape(-1, 3).astype(np.int64)
        return t + b["vstart"]


def write_obj(path, pos, uv, tris):
    with open(path, "w", newline="\n") as f:
        for p in pos:
            f.write("v %.6f %.6f %.6f\n" % tuple(p))
        if uv is not None:
            for t in uv:
                f.write("vt %.6f %.6f\n" % (t[0], 1 - t[1]))
        for a, b, c in tris + 1:
            if uv is not None:
                f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
            else:
                f.write(f"f {a} {b} {c}\n")


def main(argv):
    m = D3DMesh55(Path(argv[1]).read_bytes())
    if argv[0] == "info":
        print("verts", m.nverts, "async", hex(m.async_start), "desc", hex(m.desc_offset))
        print("attrs (type fmt layer buf off):", m.attrs)
        print("face buffers:", m.fbufs)
        print("vertex buffers:", m.vbufs)
        print("bounds", m.bounds())
        for r, run in enumerate(m.batch_runs):
            print(f"batch run {r}:")
            for p in run:
                b = m.batch(p)
                print(f"  {p:#x} mat{b['mat']} tris {b['tris']:5} fstart {b['fstart']:5} "
                      f"v {b['vmin']}-{b['vmax']} bbox " + " ".join("%.3f" % x for x in b["bbox"]))
    elif argv[0] == "obj":
        out = Path(argv[2])
        out.mkdir(parents=True, exist_ok=True)
        pos, uv = m.positions(), m.uvs()
        alltris = []
        for i, b in enumerate(m.batches):
            t = m.batch_tris(b)
            alltris.append(t)
            write_obj(out / f"batch{i}_mat{b['mat']}.obj", pos, uv, t)
        write_obj(out / "all.obj", pos, uv, np.concatenate(alltris))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
