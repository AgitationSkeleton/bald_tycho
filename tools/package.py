"""Package the included mod, optionally replacing its fixed-size head mesh."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from d3dmesh55 import D3DMesh55

root = Path(__file__).resolve().parents[1] / "Archives"
archive = root / "CP_pc_BaldTycho.ttarch2"
descriptor = root / "_resdesc_50_BaldTycho.lua"


def build(output, mesh=None):
    data = archive.read_bytes()
    if mesh:
        replacement = mesh.read_bytes()
        start = data.index(b"6VSM")
        if len(replacement) != len(data) - start:
            raise ValueError("Expected the same size as the bundled Tycho head")
        original = D3DMesh55(data[start:])
        edited = D3DMesh55(replacement)
        if edited.nverts != original.nverts or edited.vbuf_off != original.vbuf_off:
            raise ValueError("Incompatible head mesh layout")
        data = data[:start] + replacement
    with ZipFile(output, "x", ZIP_DEFLATED) as z:
        z.writestr("Archives/" + archive.name, data)
        z.write(descriptor, "Archives/" + descriptor.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("mesh", type=Path, nargs="?")
    args = parser.parse_args()
    build(args.output, args.mesh)
