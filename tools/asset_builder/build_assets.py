#!/usr/bin/env python3
"""
RenderBenchmark Asset Builder -> .rbscene (SoA meshes + precomputed RGBA8 mip chains)

Modes:
  python3 build_assets.py --mode test --out assets/test_scene.rbscene
  python3 build_assets.py --mode gltf --input slum_house.zip --out assets/slum_house.rbscene --tex-size 1024
"""

import argparse
import io
import json
import math
import os
import struct
import zipfile
from PIL import Image

RB_SCENE_MAGIC = 0x43534252  # "RBSC"
RB_SCENE_VERSION = 1
RB_ALIGN = 64

RB_MAT_ALPHA_CUTOUT = 1 << 0
RB_MAT_DOUBLE_SIDED = 1 << 1

RB_LIGHT_DIRECTIONAL = 0
RB_LIGHT_POINT = 1


def align_up(v, a=RB_ALIGN):
    return (v + (a - 1)) & ~(a - 1)


def pad_buf(buf, a=RB_ALIGN):
    rem = len(buf) % a
    if rem:
        buf.extend(b"\x00" * (a - rem))


# ---------------------------------------------------------------------------
# Minimal 4x4 matrix math (column-major for glTF compatibility)
# ---------------------------------------------------------------------------
def mat4_identity():
    return [1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0]


def mat4_mul(a, b):
    r = [0.0] * 16
    for c in range(4):
        for row in range(4):
            r[c * 4 + row] = (
                a[0 * 4 + row] * b[c * 4 + 0] +
                a[1 * 4 + row] * b[c * 4 + 1] +
                a[2 * 4 + row] * b[c * 4 + 2] +
                a[3 * 4 + row] * b[c * 4 + 3]
            )
    return r


def mat4_from_trs(t, q, s):
    x, y, z, w = q
    sx, sy, sz = s
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0,
        (2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0,
        (2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        t[0], t[1], t[2], 1.0,
    ]


def mat4_point(m, x, y, z):
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def mat4_vec(m, x, y, z):
    return (
        m[0] * x + m[4] * y + m[8] * z,
        m[1] * x + m[5] * y + m[9] * z,
        m[2] * x + m[6] * y + m[10] * z,
    )


def normal_matrix_3x3(m):
    """Inverse-transpose of upper 3x3 of column-major mat4."""
    a00, a01, a02 = m[0], m[4], m[8]
    a10, a11, a12 = m[1], m[5], m[9]
    a20, a21, a22 = m[2], m[6], m[10]
    b01 = a22 * a11 - a12 * a21
    b11 = -a22 * a10 + a12 * a20
    b21 = a21 * a10 - a11 * a20
    det = a00 * b01 + a01 * b11 + a02 * b21
    if abs(det) < 1e-12:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    inv_det = 1.0 / det
    # Rows of inverse-transpose == cofactors * inv_det
    return (
        b01 * inv_det,
        b11 * inv_det,
        b21 * inv_det,
        (-a22 * a01 + a02 * a21) * inv_det,
        (a22 * a00 - a02 * a20) * inv_det,
        (-a21 * a00 + a01 * a20) * inv_det,
        (a12 * a01 - a02 * a11) * inv_det,
        (-a12 * a00 + a02 * a10) * inv_det,
        (a11 * a00 - a01 * a10) * inv_det,
    )


def mat3_norm_vec(nm, x, y, z):
    rx = nm[0] * x + nm[1] * y + nm[2] * z
    ry = nm[3] * x + nm[4] * y + nm[5] * z
    rz = nm[6] * x + nm[7] * y + nm[8] * z
    l = math.sqrt(rx * rx + ry * ry + rz * rz)
    if l > 1e-8:
        inv = 1.0 / l
        return (rx * inv, ry * inv, rz * inv)
    return (0.0, 1.0, 0.0)


def normalize3(x, y, z):
    l = math.sqrt(x * x + y * y + z * z)
    if l > 1e-8:
        inv = 1.0 / l
        return (x * inv, y * inv, z * inv)
    return (1.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Texture mipmap generation
# ---------------------------------------------------------------------------
def build_mip_chain(img, max_size=None):
    """Returns (w0, h0, mip_count, bytes_blob) of tightly packed RGBA8 mips."""
    img = img.convert("RGBA")
    w, h = img.size
    if max_size and (w > max_size or h > max_size):
        scale = max_size / max(w, h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        w, h = nw, nh

    blob = bytearray()
    mip_count = 0
    cur = img
    cw, ch = w, h
    while True:
        blob.extend(cur.tobytes())
        mip_count += 1
        if cw == 1 and ch == 1:
            break
        nw = max(1, cw >> 1)
        nh = max(1, ch >> 1)
        cur = cur.resize((nw, nh), Image.Resampling.BOX)
        cw, ch = nw, nh
    return w, h, mip_count, bytes(blob)


# ---------------------------------------------------------------------------
# Procedural textures for --mode test (shows off aniso + normal mapping)
# ---------------------------------------------------------------------------
def make_procedural_tile_textures(size=512):
    albedo = Image.new("RGBA", (size, size))
    normal = Image.new("RGBA", (size, size))
    apx = albedo.load()
    npx = normal.load()

    tiles = 4
    ts = size // tiles
    heights = [[0.0] * size for _ in range(size)]

    for y in range(size):
        ty = (y // ts)
        ly = (y % ts) / ts
        for x in range(size):
            tx = (x // ts)
            lx = (x % ts) / ts
            checker = (tx + ty) & 1

            # Grout border + beveled tile height
            edge = min(lx, 1.0 - lx, ly, 1.0 - ly)
            if edge < 0.05:
                h_val = 0.0
                r, g, b = 36, 38, 42
            else:
                bevel = min(1.0, (edge - 0.05) / 0.08)
                ripple = 0.06 * math.sin(lx * math.pi * 6.0) * math.cos(ly * math.pi * 6.0)
                h_val = bevel * 0.85 + ripple
                if checker == 0:
                    r, g, b = int(195 + ripple * 120), int(188 + ripple * 110), int(172 + ripple * 90)
                else:
                    r, g, b = int(68 + ripple * 80), int(78 + ripple * 90), int(96 + ripple * 100)
                # Fine grid lines make anisotropic filtering super obvious at grazing angles
                if abs(lx - 0.5) < 0.012 or abs(ly - 0.5) < 0.012:
                    r = min(255, r + 45)
                    g = min(255, g + 45)
                    b = min(255, b + 45)

            heights[y][x] = h_val
            apx[x, y] = (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)), 255)

    # Tangent-space normal map from height gradients
    strength = 6.0
    for y in range(size):
        ym = (y - 1) % size
        yp = (y + 1) % size
        for x in range(size):
            xm = (x - 1) % size
            xp = (x + 1) % size
            dx = (heights[y][xp] - heights[y][xm]) * strength
            dy = (heights[yp][x] - heights[ym][x]) * strength
            nx, ny, nz = normalize3(-dx, -dy, 1.0)
            npx[x, y] = (
                int((nx * 0.5 + 0.5) * 255.0),
                int((ny * 0.5 + 0.5) * 255.0),
                int((nz * 0.5 + 0.5) * 255.0),
                255,
            )

    return albedo, normal


def make_soa_mesh(mat_idx=0):
    return {
        "mat_idx": mat_idx,
        "px": [], "py": [], "pz": [],
        "nx": [], "ny": [], "nz": [],
        "tx": [], "ty": [], "tz": [], "tw": [],
        "u": [], "v": [],
        "idx": [],
    }


def add_quad(m, p0, p1, p2, p3, n, t, uv0, uv1, uv2, uv3):
    base = len(m["px"])
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p3, uv3)):
        m["px"].append(p[0]); m["py"].append(p[1]); m["pz"].append(p[2])
        m["nx"].append(n[0]); m["ny"].append(n[1]); m["nz"].append(n[2])
        m["tx"].append(t[0]); m["ty"].append(t[1]); m["tz"].append(t[2]); m["tw"].append(1.0)
        m["u"].append(uv[0]); m["v"].append(uv[1])
    m["idx"].extend([base, base + 1, base + 2, base, base + 2, base + 3])


def add_box(m, cx, cy, cz, sx, sy, sz, uv_scale=1.0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    # +Z front
    add_quad(m,
             (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
             (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
             (0, 0, 1), (1, 0, 0), (0, uv_scale), (uv_scale, uv_scale), (uv_scale, 0), (0, 0))
    # -Z back
    add_quad(m,
             (cx + hx, cy - hy, cz - hz), (cx - hx, cy - hy, cz - hz),
             (cx - hx, cy + hy, cz - hz), (cx + hx, cy + hy, cz - hz),
             (0, 0, -1), (-1, 0, 0), (0, uv_scale), (uv_scale, uv_scale), (uv_scale, 0), (0, 0))
    # +X right
    add_quad(m,
             (cx + hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz - hz),
             (cx + hx, cy + hy, cz - hz), (cx + hx, cy + hy, cz + hz),
             (1, 0, 0), (0, 0, -1), (0, uv_scale), (uv_scale, uv_scale), (uv_scale, 0), (0, 0))
    # -X left
    add_quad(m,
             (cx - hx, cy - hy, cz - hz), (cx - hx, cy - hy, cz + hz),
             (cx - hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz - hz),
             (-1, 0, 0), (0, 0, 1), (0, uv_scale), (uv_scale, uv_scale), (uv_scale, 0), (0, 0))
    # +Y top
    add_quad(m,
             (cx - hx, cy + hy, cz + hz), (cx + hx, cy + hy, cz + hz),
             (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
             (0, 1, 0), (1, 0, 0), (0, uv_scale), (uv_scale, uv_scale), (uv_scale, 0), (0, 0))
    # -Y bottom
    add_quad(m,
             (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
             (cx + hx, cy - hy, cz + hz), (cx - hx, cy - hy, cz + hz),
             (0, -1, 0), (1, 0, 0), (0, uv_scale), (uv_scale, uv_scale), (uv_scale, 0), (0, 0))


def build_test_scene(tex_size=512):
    albedo_img, normal_img = make_procedural_tile_textures(tex_size)
    textures = [
        build_mip_chain(albedo_img),
        build_mip_chain(normal_img),
    ]
    materials = [
        (0, 1, -1, 0, (1.0, 1.0, 1.0, 1.0)),
    ]

    floor = make_soa_mesh(0)
    # Large grazing-angle tiled floor subdivided so clipping stays clean
    grid = 8
    half = 12.0
    step = (half * 2.0) / grid
    uv_step = 2.0
    for gz in range(grid):
        z0 = -half + gz * step
        z1 = z0 + step
        for gx in range(grid):
            x0 = -half + gx * step
            x1 = x0 + step
            add_quad(floor,
                     (x0, 0.0, z1), (x1, 0.0, z1),
                     (x1, 0.0, z0), (x0, 0.0, z0),
                     (0.0, 1.0, 0.0), (1.0, 0.0, 0.0),
                     (gx * uv_step, (gz + 1) * uv_step),
                     ((gx + 1) * uv_step, (gz + 1) * uv_step),
                     ((gx + 1) * uv_step, gz * uv_step),
                     (gx * uv_step, gz * uv_step))

    # Hero cubes/pillars sitting on the floor
    add_box(floor, 0.0, 1.0, 0.0, 2.0, 2.0, 2.0, 1.0)
    add_box(floor, -3.2, 1.5, -2.5, 1.2, 3.0, 1.2, 1.0)
    add_box(floor, 3.4, 1.2, -2.0, 1.4, 2.4, 1.4, 1.0)
    add_box(floor, 0.0, 0.6, 3.0, 3.5, 1.2, 0.9, 1.0)

    lights = [
        (RB_LIGHT_DIRECTIONAL, 1.2, 0.0, (0.45, 0.85, 0.35), (1.0, 0.96, 0.88)),
        (RB_LIGHT_POINT, 4.0, 10.0, (3.5, 2.8, 3.0), (1.0, 0.45, 0.25)),
        (RB_LIGHT_POINT, 3.5, 10.0, (-3.5, 2.6, 2.2), (0.30, 0.65, 1.0)),
        (RB_LIGHT_POINT, 3.0, 9.0, (0.0, 3.5, -3.5), (0.55, 1.0, 0.45)),
    ]
    return [floor], materials, textures, lights


# ---------------------------------------------------------------------------
# glTF 2.0 loader from .zip (flattens hierarchy & merges by material)
# ---------------------------------------------------------------------------
COMP_FMT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_accessor(g, bin_data, acc_idx):
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    base_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt_c, comp_sz = COMP_FMT[acc["componentType"]]
    n_comp = TYPE_COUNT[acc["type"]]
    count = acc["count"]
    elem_sz = comp_sz * n_comp
    stride = bv.get("byteStride", elem_sz)
    s = struct.Struct("<" + fmt_c * n_comp)
    out = [None] * count
    if stride == elem_sz:
        for i in range(count):
            out[i] = s.unpack_from(bin_data, base_off + i * elem_sz)
    else:
        for i in range(count):
            out[i] = s.unpack_from(bin_data, base_off + i * stride)
    return out


def build_gltf_scene(zip_path, tex_size=1024):
    with zipfile.ZipFile(zip_path) as z:
        g = json.loads(z.read("scene.gltf").decode("utf-8"))
        bin_name = g["buffers"][0]["uri"]
        bin_data = z.read(bin_name)

        # Decode textures + precompute mips
        textures = []
        img_to_tex = {}
        for ti, tex in enumerate(g.get("textures", [])):
            img_idx = tex["source"]
            if img_idx not in img_to_tex:
                uri = g["images"][img_idx]["uri"]
                img = Image.open(io.BytesIO(z.read(uri)))
                textures.append(build_mip_chain(img, max_size=tex_size))
                img_to_tex[img_idx] = len(textures) - 1

        # Build materials
        materials = []
        for mat in g.get("materials", []):
            pbr = mat.get("pbrMetallicRoughness", {})
            bc = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
            albedo_tex = -1
            if "baseColorTexture" in pbr:
                src = g["textures"][pbr["baseColorTexture"]["index"]]["source"]
                albedo_tex = img_to_tex[src]
            normal_tex = -1
            if "normalTexture" in mat:
                src = g["textures"][mat["normalTexture"]["index"]]["source"]
                normal_tex = img_to_tex[src]
            emissive_tex = -1
            if "emissiveTexture" in mat:
                src = g["textures"][mat["emissiveTexture"]["index"]]["source"]
                emissive_tex = img_to_tex[src]

            flags = 0
            if mat.get("alphaMode") in ("MASK", "BLEND"):
                flags |= RB_MAT_ALPHA_CUTOUT
            if mat.get("doubleSided", False):
                flags |= RB_MAT_DOUBLE_SIDED

            materials.append((albedo_tex, normal_tex, emissive_tex, flags, tuple(bc)))

        if not materials:
            materials.append((-1, -1, -1, 0, (1.0, 1.0, 1.0, 1.0)))

        # Merge primitives by material index
        batches = [make_soa_mesh(mi) for mi in range(len(materials))]

        nodes = g.get("nodes", [])
        meshes = g.get("meshes", [])
        scene = g["scenes"][g.get("scene", 0)]

        # Pre-cache accessor reads per primitive to avoid redundant unpacks
        prim_cache = {}

        def visit_node(node_idx, parent_m):
            node = nodes[node_idx]
            if "matrix" in node:
                local_m = node["matrix"]
            else:
                t = node.get("translation", [0.0, 0.0, 0.0])
                q = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
                s = node.get("scale", [1.0, 1.0, 1.0])
                local_m = mat4_from_trs(t, q, s)
            world_m = mat4_mul(parent_m, local_m)

            if "mesh" in node:
                nm = normal_matrix_3x3(world_m)
                mesh = meshes[node["mesh"]]
                for pi, prim in enumerate(mesh.get("primitives", [])):
                    if prim.get("mode", 4) != 4:
                        continue
                    key = (node["mesh"], pi)
                    if key not in prim_cache:
                        attrs = prim["attributes"]
                        pos = read_accessor(g, bin_data, attrs["POSITION"])
                        nrm = read_accessor(g, bin_data, attrs["NORMAL"]) if "NORMAL" in attrs else [(0.0, 1.0, 0.0)] * len(pos)
                        tan = read_accessor(g, bin_data, attrs["TANGENT"]) if "TANGENT" in attrs else [(1.0, 0.0, 0.0, 1.0)] * len(pos)
                        uv = read_accessor(g, bin_data, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else [(0.0, 0.0)] * len(pos)
                        idx = [x[0] for x in read_accessor(g, bin_data, prim["indices"])] if "indices" in prim else list(range(len(pos)))
                        prim_cache[key] = (pos, nrm, tan, uv, idx)

                    pos, nrm, tan, uv, idx = prim_cache[key]
                    mi = prim.get("material", 0)
                    b = batches[mi]
                    vbase = len(b["px"])
                    for i in range(len(pos)):
                        px, py, pz = mat4_point(world_m, pos[i][0], pos[i][1], pos[i][2])
                        nx, ny, nz = mat3_norm_vec(nm, nrm[i][0], nrm[i][1], nrm[i][2])
                        tx, ty, tz = mat4_vec(world_m, tan[i][0], tan[i][1], tan[i][2])
                        tx, ty, tz = normalize3(tx, ty, tz)
                        b["px"].append(px); b["py"].append(py); b["pz"].append(pz)
                        b["nx"].append(nx); b["ny"].append(ny); b["nz"].append(nz)
                        b["tx"].append(tx); b["ty"].append(ty); b["tz"].append(tz); b["tw"].append(tan[i][3])
                        b["u"].append(uv[i][0]); b["v"].append(uv[i][1])
                    b["idx"].extend(vbase + ii for ii in idx)

            for child in node.get("children", []):
                visit_node(child, world_m)

        for root in scene.get("nodes", []):
            visit_node(root, mat4_identity())

        # Drop empty batches
        batches = [b for b in batches if b["idx"]]

        # Center XZ and ground Y=0, normalize height to ~5.0 units so camera frames nicely
        min_x = min_y = min_z = float("inf")
        max_x = max_y = max_z = float("-inf")
        for b in batches:
            min_x = min(min_x, min(b["px"])); max_x = max(max_x, max(b["px"]))
            min_y = min(min_y, min(b["py"])); max_y = max(max_y, max(b["py"]))
            min_z = min(min_z, min(b["pz"])); max_z = max(max_z, max(b["pz"]))

        cx = (min_x + max_x) * 0.5
        cz = (min_z + max_z) * 0.5
        height = max(1e-5, max_y - min_y)
        span = max(max_x - min_x, max_y - min_y, max_z - min_z)
        scale = 6.0 / max(1e-5, span)

        for b in batches:
            b["px"] = [(x - cx) * scale for x in b["px"]]
            b["py"] = [(y - min_y) * scale for y in b["py"]]
            b["pz"] = [(z - cz) * scale for z in b["pz"]]

        lights = [
            (RB_LIGHT_DIRECTIONAL, 1.35, 0.0, (0.55, 0.78, 0.35), (1.0, 0.95, 0.86)),
            (RB_LIGHT_POINT, 5.0, 12.0, (4.0, 2.5, 3.5), (1.0, 0.65, 0.35)),
            (RB_LIGHT_POINT, 4.0, 12.0, (-4.0, 3.0, 2.0), (0.40, 0.65, 1.0)),
            (RB_LIGHT_POINT, 3.5, 10.0, (0.0, 3.2, -4.0), (1.0, 0.45, 0.45)),
        ]
        return batches, materials, textures, lights


# ---------------------------------------------------------------------------
# Binary writer (.rbscene)
# ---------------------------------------------------------------------------
def write_rbscene(out_path, meshes, materials, textures, lights):
    buf = bytearray()
    header_size = 80
    buf.extend(b"\x00" * header_size)
    pad_buf(buf)

    # Reserve descriptor tables
    meshes_off = len(buf)
    buf.extend(b"\x00" * (len(meshes) * 152))
    pad_buf(buf)

    materials_off = len(buf)
    buf.extend(b"\x00" * (len(materials) * 32))
    pad_buf(buf)

    textures_off = len(buf)
    buf.extend(b"\x00" * (len(textures) * 32))
    pad_buf(buf)

    lights_off = len(buf)
    for ltype, intensity, radius, p, c in lights:
        buf.extend(struct.pack("<IffI3ff3ff", ltype, intensity, radius, 0, p[0], p[1], p[2], 0.0, c[0], c[1], c[2], 0.0))
    pad_buf(buf)

    camera_off = len(buf)

    # Write materials table
    for i, (albedo_t, normal_t, emis_t, flags, bc) in enumerate(materials):
        struct.pack_into("<iiiI4f", buf, materials_off + i * 32,
                         albedo_t, normal_t, emis_t, flags, bc[0], bc[1], bc[2], bc[3])

    # Write texture blobs + descriptors
    for i, (w, h, mips, blob) in enumerate(textures):
        pad_buf(buf)
        data_off = len(buf)
        buf.extend(blob)
        struct.pack_into("<IIIIQQ", buf, textures_off + i * 32,
                         w, h, mips, 0, data_off, len(blob))

    # Write SoA mesh arrays + descriptors
    def write_f32(vals):
        pad_buf(buf)
        off = len(buf)
        buf.extend(struct.pack(f"<{len(vals)}f", *vals))
        return off

    def write_u32(vals):
        pad_buf(buf)
        off = len(buf)
        buf.extend(struct.pack(f"<{len(vals)}I", *vals))
        return off

    for i, m in enumerate(meshes):
        vcount = len(m["px"])
        icount = len(m["idx"])
        px_off = write_f32(m["px"])
        py_off = write_f32(m["py"])
        pz_off = write_f32(m["pz"])
        nx_off = write_f32(m["nx"])
        ny_off = write_f32(m["ny"])
        nz_off = write_f32(m["nz"])
        tx_off = write_f32(m["tx"])
        ty_off = write_f32(m["ty"])
        tz_off = write_f32(m["tz"])
        tw_off = write_f32(m["tw"])
        u_off = write_f32(m["u"])
        v_off = write_f32(m["v"])
        idx_off = write_u32(m["idx"])
        aabb_min = (min(m["px"]), min(m["py"]), min(m["pz"]))
        aabb_max = (max(m["px"]), max(m["py"]), max(m["pz"]))
        struct.pack_into("<IIII13Q3f3fQ", buf, meshes_off + i * 152,
                         vcount, icount, m["mat_idx"], 0,
                         px_off, py_off, pz_off,
                         nx_off, ny_off, nz_off,
                         tx_off, ty_off, tz_off, tw_off,
                         u_off, v_off, idx_off,
                         aabb_min[0], aabb_min[1], aabb_min[2],
                         aabb_max[0], aabb_max[1], aabb_max[2], 0)

    pad_buf(buf)
    total_size = len(buf)
    struct.pack_into("<8I6Q", buf, 0,
                     RB_SCENE_MAGIC, RB_SCENE_VERSION,
                     len(meshes), len(materials), len(textures), len(lights), 0, 0,
                     total_size, meshes_off, materials_off, textures_off, lights_off, camera_off)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf)

    total_tris = sum(len(m["idx"]) // 3 for m in meshes)
    total_verts = sum(len(m["px"]) for m in meshes)
    print(f"Wrote {out_path}: {total_size / (1024*1024):.2f} MB | "
          f"{len(meshes)} meshes, {total_verts:,} verts, {total_tris:,} tris, "
          f"{len(materials)} mats, {len(textures)} textures, {len(lights)} lights")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["test", "gltf"], required=True)
    ap.add_argument("--input", help="Path to glTF zip (for --mode gltf)")
    ap.add_argument("--out", required=True, help="Output .rbscene path")
    ap.add_argument("--tex-size", type=int, default=1024, help="Max texture dimension (default 1024 for gltf, 512 for test)")
    args = ap.parse_args()

    if args.mode == "test":
        meshes, mats, texs, lights = build_test_scene(tex_size=min(args.tex_size, 512))
    else:
        if not args.input:
            raise SystemExit("--input required for --mode gltf")
        meshes, mats, texs, lights = build_gltf_scene(args.input, tex_size=args.tex_size)

    write_rbscene(args.out, meshes, mats, texs, lights)


if __name__ == "__main__":
    main()
