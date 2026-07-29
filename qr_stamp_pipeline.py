#!/usr/bin/env python3
"""
qr_stamp_pipeline.py
---------------------
Generates a print-ready, watertight STL stamp directly from a URL.

Built for Portl (portl.art) — physical wall art with embedded QR codes.
Bypasses SVG -> Tinkercad import entirely, since Tinkercad's SVG importer
mishandles compound-path fill-rules and corrupts QR finder patterns
(puts holes in the anchor squares). Instead this script builds the QR
bumps as a boolean union of one solid box per dark module, unioned onto
a solid base plate -- a heightfield built directly from watertight
primitives, so there's no polygon-with-holes triangulation step to
fail in the first place.

Usage:
    python qr_stamp_pipeline.py "https://portl.art/a/Jm7Kq4NxL2Pa"

Output:
    <slug>.stl   -- print-ready 3D model
    <slug>.png   -- 2D preview of the QR code
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import qrcode
import trimesh
from shapely.geometry import box
from shapely.ops import unary_union


def slugify(url: str) -> str:
    """Turn a URL into a filesystem-safe base filename."""
    stripped = re.sub(r"^https?://", "", url)
    return re.sub(r"[^a-zA-Z0-9]+", "_", stripped).strip("_")[:60] or "qr_stamp"


def build_qr_matrix(url: str, error_correction=qrcode.constants.ERROR_CORRECT_H):
    """Encode the URL into a QR code and return the boolean module matrix."""
    qr = qrcode.QRCode(
        error_correction=error_correction,
        box_size=1,
        border=2,  # quiet zone, required for reliable scanning
    )
    qr.add_data(url)
    qr.make(fit=True)
    matrix = qr.get_matrix()  # list[list[bool]], True = dark module
    return np.array(matrix, dtype=bool)


def modules_to_polygon(matrix: np.ndarray, module_size: float):
    """
    Boundary-trace the dark modules into a single (possibly multi-part)
    shapely polygon, used for the 2D preview / footprint math. Finder
    patterns produce polygons-with-holes (the white ring inside each
    corner square) which downstream mesh triangulation handles poorly,
    so the actual 3D mesh is NOT built by extruding this polygon
    directly -- see build_mesh(), which unions per-module solids
    instead, avoiding holed-polygon triangulation entirely.
    """
    rows, cols = matrix.shape
    squares = []
    for r in range(rows):
        for c in range(cols):
            if matrix[r, c]:
                x0, y0 = c * module_size, (rows - 1 - r) * module_size
                squares.append(box(x0, y0, x0 + module_size, y0 + module_size))
    merged = unary_union(squares)
    return merged


def build_mesh(
    url: str,
    target_footprint_in: float = 2.0,
    base_thickness_mm: float = 3.0,
    bump_height_mm: float = 1.7,
):
    """
    Build a watertight stamp mesh:
      - a solid base plate (base_thickness_mm tall)
      - QR bumps rising bump_height_mm above the plate

    Returns (trimesh.Trimesh, matrix) for the caller to inspect/export.
    """
    matrix = build_qr_matrix(url)
    rows, cols = matrix.shape

    target_footprint_mm = target_footprint_in * 25.4
    module_size = target_footprint_mm / cols  # square grid, cols == rows

    # --- base plate ---
    plate_w = cols * module_size
    plate_h = rows * module_size
    base = trimesh.creation.box(extents=[plate_w, plate_h, base_thickness_mm])
    base.apply_translation([plate_w / 2, plate_h / 2, base_thickness_mm / 2])

    # --- QR bumps ---
    # Extruding the merged QR polygon directly is unreliable: finder
    # patterns produce polygons-with-holes (the white ring inside each
    # corner square), and earcut/triangle triangulation of holed
    # polygons produces non-manifold results often enough to matter.
    # Instead, build one box per dark module and boolean-union them —
    # boxes triangulate trivially, and the union collapses shared
    # internal faces, giving a clean watertight solid either way.
    module_boxes = []
    for r in range(rows):
        for c in range(cols):
            if matrix[r, c]:
                x0, y0 = c * module_size, (rows - 1 - r) * module_size
                b = trimesh.creation.box(extents=[module_size, module_size, bump_height_mm])
                b.apply_translation([
                    x0 + module_size / 2,
                    y0 + module_size / 2,
                    base_thickness_mm + bump_height_mm / 2,
                ])
                module_boxes.append(b)

    bumps = trimesh.boolean.union(module_boxes, engine="manifold")

    # union into a single manifold solid
    combined = trimesh.boolean.union([base, bumps], engine="manifold")

    return combined, matrix


def save_preview_png(matrix: np.ndarray, path: Path):
    """Render a simple 2D PNG preview of the QR matrix (for the record)."""
    from PIL import Image

    scale = 10  # px per module
    rows, cols = matrix.shape
    img = Image.new("L", (cols * scale, rows * scale), color=255)
    px = img.load()
    for r in range(rows):
        for c in range(cols):
            if matrix[r, c]:
                for dy in range(scale):
                    for dx in range(scale):
                        px[c * scale + dx, r * scale + dy] = 0
    img.save(path)


def watertight_check(mesh: trimesh.Trimesh) -> bool:
    """Self-check run automatically on every export."""
    ok = mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    status = "PASS" if ok else "FAIL"
    print(f"[watertight check] {status} "
          f"(watertight={mesh.is_watertight}, "
          f"consistent_winding={mesh.is_winding_consistent}, "
          f"volume={mesh.volume:.2f} mm^3)")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Generate a print-ready STL QR stamp from a URL.")
    parser.add_argument("url", help="Destination URL to encode")
    parser.add_argument("--footprint", type=float, default=2.0, help="Target width/height in inches (default: 2.0)")
    parser.add_argument("--base", type=float, default=3.0, help="Base plate thickness in mm (default: 3.0)")
    parser.add_argument("--bump", type=float, default=1.7, help="Raised QR bump height in mm (default: 1.7)")
    parser.add_argument("--outdir", default=".", help="Output directory (default: current dir)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    slug = slugify(args.url)

    print(f"Encoding: {args.url}")
    mesh, matrix = build_mesh(
        args.url,
        target_footprint_in=args.footprint,
        base_thickness_mm=args.base,
        bump_height_mm=args.bump,
    )

    ok = watertight_check(mesh)
    if not ok:
        print("WARNING: mesh failed watertight check — inspect before sending to print.", file=sys.stderr)

    # STL is a triangle soup with no shared-vertex indexing, so 32-bit
    # float rounding on export can make coincident vertices between
    # adjacent boxes disagree by a few nanometers after a reload —
    # cosmetic, but it trips watertight checks in slicers. Snap
    # vertices to a fine tolerance before export so the round-tripped
    # file matches the in-memory result.
    mesh.merge_vertices(digits_vertex=8)

    stl_path = outdir / f"{slug}.stl"
    png_path = outdir / f"{slug}.png"
    mesh.export(stl_path)
    save_preview_png(matrix, png_path)

    print(f"QR grid: {matrix.shape[0]}x{matrix.shape[1]} modules")
    print(f"Wrote: {stl_path}")
    print(f"Wrote: {png_path}")


if __name__ == "__main__":
    main()
