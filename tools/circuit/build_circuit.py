"""Offline build of the labelled NAc circuit, public/circuit.bin (Snudda's method, our own code).

1. Templates: real dendrites. Park et al. 2025 Dendritome ACB MSNs, Yang-lab striatal PV and SST
   interneurons (NeuroMorpho.Org Yang_XW, CC BY 4.0); a striatal ChIN from the EBRAINS deposit of the
   Snudda morphologies (CC BY-SA 4.0). Resampled at 2 um, light low-pass of tracing jitter, real taper
   profile (Smith rat NAc diameters). z is not rescaled: Park 2025's flat z comes from truncation at
   section cuts, so templates are cells whose somas sit near the section centre, randomly rotated.
2. Axons: MSNs get real local axons (SEU-ALLEN full reconstructions, Peng et al. 2021; cropped to
   400 um, main axon turned toward the pallidum); interneuron axons are synthesised (axon.py).
3. Population: uniform random placement at 80,500 neurons/mm^3 (Hjorth 2020), 47.5/47.5% dSPN/iSPN,
   1.3% FS, 1.1% ChIN, 0.8% LTS, 15 um minimum soma spacing, uniform random 3D rotations.
   Labelled cells (the anchors) are members of that population chosen for composition.
4. Touch detection: every 3 um voxel shared by an axon of A and a dendrite of B is a putative
   synapse (Hjorth et al. 2021). Then per-pair pruning with the parameters of the published 2020
   network: distance rule, f1, softMax, mu2, a3.
5. Output: public/circuit.bin (gzip), and a summary in build/circuit-report.json.

The source reconstructions are not in the repository; the README says where each comes from and
sources.txt lists the files. They are read from refs/ (or --refs DIR):
  dendritome/swc/            Park 2025 Dendritome cells, NeuroMorpho.Org archive Yang_XW
  yang-interneurons/         the Yang_XW PV and SST cells named in INTER
  ebrains-striatum/swc/      the EBRAINS striatal neuron deposit (KG 10.25493/adrk-vjp)
  seu-allen/ventral/         SEU-ALLEN full reconstructions with the soma in ventral striatum
  seu-allen/caudoputamen/    and in the caudoputamen

uv run --no-project --with numpy python -I tools/circuit/build_circuit.py [--refs DIR]
"""
from __future__ import annotations

import gzip
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import axon  # noqa: E402
import morph  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REFS = Path(sys.argv[sys.argv.index("--refs") + 1]) if "--refs" in sys.argv else ROOT / "refs"
DENDRITOME = REFS / "dendritome/swc"
YANG = REFS / "yang-interneurons"
EBRAINS = REFS / "ebrains-striatum/swc"
SEU = [REFS / "seu-allen/ventral", REFS / "seu-allen/caudoputamen"]
OUT = ROOT / "public" / "circuit.bin"
REPORT = ROOT / "build" / "circuit-report.json"
SEED = 20261213

# type codes shared with src/tissue (Label enum): 0 D1, 1 D2, 2 ChAT, 3 PV, 9 SST
D1, D2, CHAT, PV, SST = 0, 1, 2, 3, 9
TYPE_NAME = {D1: "dSPN", D2: "iSPN", CHAT: "ChIN", PV: "FS", SST: "LTS"}

MSN = {  # NeuroMorpho id -> (type, file name). Chosen by eye among cells whose soma sits near the middle
    # of their own z extent (Park 2025: cells near a section cut are truncated, which is what flattens z).
    304613: (D1, "0082_10-3_30x_02B_xyz-1381-5637-324"), 304616: (D1, "0391_10-3_30x_03B_xyz-6606-7079-284"),
    304643: (D1, "450_07-1_30x_03A_xyz-10895-5281-367"), 306762: (D1, "301_07-1_30x_02B_xyz-3670-9146-275"),
    303658: (D1, "0062_10-3_30x_02A_xyz-10429-5521-313"), 303803: (D1, "0131_10-3_30x_02B_xyz-4588-5569-122"),
    304222: (D1, "053_08-1_30x_02B_xyz-7491-6388-182"), 306243: (D1, "313_07-1_30x_02B_xyz-5046-6069-328"),
    306846: (D2, "304_07-1_30x_02B_xyz-3912-4231-200"), 304255: (D2, "h15-1_01_xyz-7968-4912-265"),
    306450: (D2, "0068_10-3_30x_02A_xyz-10952-8567-390"), 304263: (D2, "296_07-1_30x_02B_xyz-3306-4033-242"),
    303842: (D2, "0130_10-3_30x_02B_xyz-4525-5546-254"), 304708: (D2, "427_07-1_30x_03A_xyz-9708-6374-223"),
    304631: (D2, "404_07-1_30x_03A_xyz-7986-5347-310"), 303937: (D2, "0055_10-3_30x_02A_xyz-10004-6414-193"),
}
INTER = [
    ("PV", PV, YANG / "2020-03-11_10-36-30PV-MORF3MJ01-4V5-647PV488-30x02Str01.swc", 1.0, 159786, "CC BY 4.0"),
    ("SSTa", SST, YANG / "2020-03-11_13-01-38SST-MORF3Mb01-1V5-647SST488-30x02Str_a.swc", 1.0, 159778, "CC BY 4.0"),
    ("SSTc", SST, YANG / "2020-03-11_13-01-38SST-MORF3Mb01-1V5-647SST488-30x02Str_c.swc", 1.0, 159893, "CC BY 4.0"),
    ("ChIN", CHAT, EBRAINS / "str-chin-sbj4-170614_cell6-v20200221/17JUL301751_170614_no6_MD_cell_1_x63-cor-rep-res5.swc",
     1.0, None, "CC BY-SA 4.0"),
]
SOMA_R = {D1: (6.0, 7.4), D2: (6.0, 7.6), PV: (6.2, 7.2), SST: (6.4, 7.6), CHAT: (10.5, 12.0)}
AXON_KIND = {D1: "msn", D2: "msn", PV: "fs", SST: "lts", CHAT: "chin"}

# Smith rat NAc dendrite diameters by path distance from the soma, as radii
TAPER_S = np.array([0, 10, 25, 50, 100, 150, 400.0])
TAPER_R = np.array([1.06, 0.92, 0.70, 0.60, 0.53, 0.49, 0.46])
TAPER_GAIN = {D1: 1.0, D2: 0.97, PV: 0.95, SST: 1.1, CHAT: 1.45}

# Snudda pruning parameters of the published 2020 network: (dist rule, f1, softMax, mu2, a3)
DIST_DISTAL = lambda d: 1 - np.exp(-((0.4 * d / 60.0) ** 2))  # noqa: E731
DIST_PROX = lambda d: np.exp(-((0.5 * d / 60.0) ** 2))  # noqa: E731
# SPN->SPN refit for our geometry (real NAc dendrites + real SEU axons), the way Snudda fits these
# parameters to paired recordings: distances x1.3 (our NAc dendrites are ~0.75x the size of the dorsal
# SPNs Snudda used), f1 x2.6 (cap 1), mu2 2.0, by grid search: p(<50 um) 0.32/0.13/0.21/0.33
# against Snudda 0.31/0.08/0.30/0.36 and Taverna 2008 0.26/0.06/0.27/0.36 (dd/di/id/ii).
DIST_NAC = lambda d: DIST_DISTAL(1.3 * d)  # noqa: E731
RULES = {
    (D1, D1): (DIST_NAC, min(1, 0.38 * 2.6), 3, 2.0, 1.0),
    (D1, D2): (DIST_NAC, min(1, 0.20 * 2.6), 3, 2.0, 1.0),
    (D2, D1): (DIST_NAC, min(1, 0.30 * 2.6), 4, 2.0, 1.0),
    (D2, D2): (DIST_NAC, min(1, 0.55 * 2.6), 4, 2.0, 1.0),
    (PV, D1): (DIST_PROX, 0.50, 5, 2.0, 1.0),
    (PV, D2): (DIST_PROX, 0.50, 5, 2.0, 0.9),
    (PV, PV): (None, 0.15, 5, 2.0, 1.0),
    (CHAT, D1): (None, 0.50, 10, 15.0, 0.1),
    (CHAT, D2): (None, 0.50, 10, 10.0, 0.1),
    (SST, D1): (DIST_DISTAL, 1.0, 15, 3.0, 0.3),
    (SST, D2): (DIST_DISTAL, 1.0, 15, 3.0, 0.3),
}

# Block (um): origin at screen centre, z=0 the focal plane, +z away from the eye.
BLOCK = np.array([[-640.0, 640.0], [-470.0, 470.0], [-230.0, 330.0]])
DENSITY = 80500e-9  # per um^3
VOX = 3.0

# Sampling windows in one continuous population. Pick the nearest cell of the requested type
# *after* packing, before computing any contacts. Peripheral somata contribute incoming arbors.
LABELLED = [
    (-132, -34, -9, D1), (126, 46, 8, D2), (35, -102, -7, D1), (-58, 92, 30, D2),
    (141, -63, -22, PV), (-153, 80, 42, SST), (-62, -89, -55, D2), (183, 91, -52, D1),
    (39, 11, 80, D2), (-66, 18, -89, D1), (-189, -65, 68, D1), (96, -132, 58, D2),
    (-250, 2, -9, D2), (236, -17, 3, D1), (-106, 144, 2, D1), (58, 132, -28, D2),
    (-19, -171, 46, D2), (0, 208, 44, D1), (-15, 59, -121, D1), (87, -36, 118, D2),
    (-119, -120, 99, CHAT), (-192, 56, -115, D2), (18, -65, -145, D2), (141, 101, 128, D1),
]


# Main MSN axons all leave toward the pallidum: one world direction (right, down and deeper in the
# section), with a random roll and ~12 degrees of spread per cell. Collaterals are symmetric about it.
MAIN_DIR = np.array([0.36, 0.50, 0.79]) / np.linalg.norm([0.36, 0.50, 0.79])


def _skew(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def _axis_angle(a, t):
    K = _skew(a)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def axon_rotations(rng, types, R, exits):
    b = MAIN_DIR
    out = R.copy()
    for i, t in enumerate(types):
        if t not in (D1, D2):
            continue
        a = exits[i]
        vx = _skew(np.cross(a, b))
        to_main = np.eye(3) + vx + vx @ vx / (1 + a @ b)
        tilt_axis = np.cross(MAIN_DIR, rng.normal(size=3))
        tilt_axis /= np.linalg.norm(tilt_axis)
        out[i] = _axis_angle(tilt_axis, rng.normal(scale=0.21)) @ to_main @ _axis_angle(a, rng.uniform(0, 2 * math.pi))
    return out


def seu_axons():
    """Real MSN axons (SEU-ALLEN full reconstructions, Peng et al. 2021): striatal cells whose local
    collateral (within 250 um) is 1.5-6 mm and whole axon 5-30 mm (MSN-like projection). Cropped to the
    part connected to the soma within 400 um, resampled at 2 um, two low-pass passes for tracing jitter.
    Returns trees and each one's exit direction (where the main axon leaves the crop)."""
    out = []
    for d in SEU:
        for f in sorted(d.glob("*.swc")):
            a = morph.tree(morph.load(f), step=2.0, smooth=2, kinds=(2,))
            if len(a.pos) < 20:
                continue
            seg = np.r_[0, np.linalg.norm(a.pos[1:] - a.pos[np.maximum(a.parent[1:], 0)], axis=1)]
            seg[a.parent < 0] = 0
            r = np.linalg.norm(a.pos, axis=1)
            if not (1500 < seg[r < 250].sum() < 6000 and 5000 < seg.sum() < 30000):
                continue
            keep = np.zeros(len(r), bool)
            for i in range(len(r)):
                p = a.parent[i]
                keep[i] = r[i] < 400 and (p < 0 or keep[p])
            idx = np.where(keep)[0]
            remap = -np.ones(len(r), int)
            remap[idx] = np.arange(len(idx))
            t = morph.Tree(a.pos[idx], np.full(len(idx), 0.2), np.where(a.parent[idx] >= 0, remap[a.parent[idx]], -1),
                           a.s[idx], np.ones(len(idx), bool), a.order[idx], a.soma_radius, f.stem)
            far = int(np.argmax(np.linalg.norm(t.pos, axis=1)))
            out.append((t, t.pos[far] / (np.linalg.norm(t.pos[far]) or 1)))
    return out


def rot_matrices(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


def taper(t: morph.Tree, kind: int, soma_r: float):
    """Real taper by path distance from the soma surface, with a little of the traced variation kept."""
    s = np.maximum(0, t.s - soma_r)
    base = np.interp(s, TAPER_S, TAPER_R) * TAPER_GAIN[kind]
    traced = t.rad.copy()
    ref = np.median(traced) or 1
    var = np.clip((traced / ref) ** 0.3, 0.82, 1.22)
    return base * var


def load_templates():
    tpl = []
    rng = np.random.default_rng(SEED)
    for nmo, (kind, name) in MSN.items():
        swc = morph.load(DENDRITOME / (name + ".swc"))
        soma_r = float(rng.uniform(*SOMA_R[kind]))
        t = morph.tree(swc, step=2.0, smooth=1, zscale=1.0)
        t = reroot(t, soma_r)
        t.rad = taper(t, kind, soma_r)
        tpl.append(dict(name=name, nmo=nmo, kind=kind, tree=t, soma_r=soma_r, licence="CC BY 4.0",
                        source="Park et al. 2025 (NeuroMorpho.Org Yang_XW)"))
    for name, kind, path, zs, nmo, lic in INTER:
        swc = morph.load(path)
        soma_r = float(rng.uniform(*SOMA_R[kind]))
        t = morph.tree(swc, step=2.0, smooth=1, zscale=zs)
        t = reroot(t, soma_r)
        t.rad = taper(t, kind, soma_r)
        tpl.append(dict(name=name, nmo=nmo, kind=kind, tree=t, soma_r=soma_r, licence=lic,
                        source="Park et al. 2025 / Yang lab (NeuroMorpho.Org Yang_XW)" if nmo else
                        "Hjorth et al. 2020 / EBRAINS (KG 10.25493/adrk-vjp)"))
    return tpl


def reroot(t: morph.Tree, soma_r: float) -> morph.Tree:
    """Stem roots sit on the (re-sized) soma surface; s is path distance from the soma centre."""
    pos = t.pos.copy()
    s = t.s.copy()
    for i in np.where(t.parent < 0)[0]:
        d = pos[i]
        L = np.linalg.norm(d) or 1
        pos[i] = d / L * soma_r * 0.85
    # recompute s along the tree (DFS order: parent precedes child)
    for i in range(len(pos)):
        p = t.parent[i]
        s[i] = np.linalg.norm(pos[i]) if p < 0 else s[p] + np.linalg.norm(pos[i] - pos[p])
    return morph.Tree(pos, t.rad, t.parent, s, t.axon, t.order, soma_r, t.name)


SOMA_NODE = 65535


def densify(t: morph.Tree, spacing=1.0, soma=False):
    """Points every ~1 um along every segment, each tagged with its child node index and path distance.
    With soma=True the soma volume is sampled too (node SOMA_NODE, s=0): Snudda voxelises somata."""
    pts, node, s = [t.pos], [np.arange(len(t.pos))], [t.s]
    if soma:
        g = np.arange(-t.soma_radius, t.soma_radius + 0.01, 1.5)
        X, Y, Z = np.meshgrid(g, g, g)
        sp = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        sp = sp[np.linalg.norm(sp, axis=1) <= t.soma_radius]
        pts.append(sp); node.append(np.full(len(sp), SOMA_NODE)); s.append(np.zeros(len(sp)))
    has = t.parent >= 0
    c = np.where(has)[0]
    p = t.parent[c]
    seg = np.linalg.norm(t.pos[c] - t.pos[p], axis=1)
    m = int(np.ceil(seg.max() / spacing)) if len(seg) else 1
    for k in range(1, m):
        f = k / m
        pts.append(t.pos[p] + (t.pos[c] - t.pos[p]) * f)
        node.append(c)
        s.append(t.s[p] + seg * f)
    return np.vstack(pts), np.concatenate(node), np.concatenate(s)


def place(rng):
    vol = np.prod(BLOCK[:, 1] - BLOCK[:, 0])
    n = int(vol * DENSITY)
    frac = np.array([0.475, 0.475, 0.013, 0.011, 0.008])  # Hjorth 2020 composition (CR/THIN/NGF omitted)
    types = rng.choice([D1, D2, PV, CHAT, SST], size=n, p=frac / frac.sum())
    pos = np.zeros((n, 3))
    cell = 15.0
    grid: dict[tuple, list[int]] = {}
    placed = 0

    def ok(p):
        key = tuple((p // cell).astype(int))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if np.sum((pos[j] - p) ** 2) < 15.0 ** 2:
                            return False
        return True

    def put(p, t):
        nonlocal placed
        pos[placed] = p
        types[placed] = t
        grid.setdefault(tuple((p // cell).astype(int)), []).append(placed)
        placed += 1

    tries = 0
    while placed < n and tries < n * 30:
        tries += 1
        p = BLOCK[:, 0] + rng.random(3) * (BLOCK[:, 1] - BLOCK[:, 0])
        if ok(p):
            put(p, types[placed])
    pos, types = pos[:placed], types[:placed]
    # Keep the selected records first, as required by the packed partner indices.
    for i, (x, y, z, kind) in enumerate(LABELLED):
        candidates = i + np.flatnonzero(types[i:] == kind)
        j = candidates[np.argmin(np.linalg.norm(pos[candidates] - [x, y, z], axis=1))]
        pos[[i, j]] = pos[[j, i]]
        types[[i, j]] = types[[j, i]]
        print(i, TYPE_NAME[kind], pos[i].round(1))
    q = rng.normal(size=(placed, 4))
    return pos, types, q / np.linalg.norm(q, axis=1, keepdims=True)


def key_of(p):
    v = np.floor((p - np.array([-2000.0, -2000.0, -2000.0])) / VOX).astype(np.int64)
    return (v[..., 0] << 42) | (v[..., 1] << 21) | v[..., 2]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    tpl = load_templates()
    by_kind = {k: [i for i, t in enumerate(tpl) if t["kind"] == k] for k in (D1, D2, PV, SST, CHAT)}
    print(f"templates {len(tpl)} in {time.time()-t0:.1f}s")

    # axon library: real SEU axons for MSNs; interneuron axons synthesised (no striatal reconstruction)
    real = seu_axons()
    lib = {"fs": 4, "lts": 6, "chin": 4}
    axons = {k: [axon.grow(k, np.random.default_rng(SEED + 1000 * j + i), soma_r=7.0, step=2.0)
                 for i in range(n)] for j, (k, n) in enumerate(lib.items())}
    axons["msn"] = [t for t, _ in real]
    exit_of = [e for _, e in real]
    print(f"axon library ({len(real)} real MSN axons) in {time.time()-t0:.1f}s")

    pos, types, quat = place(rng)
    n = len(pos)
    R = rot_matrices(quat)
    nl = len(LABELLED)
    # template and axon choice per cell; labelled cells get distinct templates/axons where possible
    tid = np.array([rng.choice(by_kind[t]) for t in types])
    aid = np.array([rng.integers(len(axons[AXON_KIND[t]])) for t in types])
    used = {}
    for i in range(nl):
        k = types[i]
        pool = [j for j in by_kind[k] if j not in used.get(k, set())] or by_kind[k]
        tid[i] = pool[rng.integers(len(pool))]
        used.setdefault(k, set()).add(int(tid[i]))
        ak = AXON_KIND[k]
        aid[i] = i % len(axons[ak])
    exits = [exit_of[aid[i]] if types[i] in (D1, D2) else None for i in range(n)]
    Ra = axon_rotations(np.random.default_rng(SEED + 3), types, R, exits)
    print(f"placed {n} cells ({np.bincount(types, minlength=10)[[0,1,3,9,2]]} D1 D2 PV SST ChAT) in {time.time()-t0:.1f}s")

    # dense sample points per template (local frame)
    dpts = [densify(t["tree"], soma=True) for t in tpl]
    apts = {k: [densify(a) for a in v] for k, v in axons.items()}

    # labelled lookup tables: voxel -> list of (cell, node, s)
    def table(points_of, rot):
        keys, cells, nodes, ss = [], [], [], []
        for i in range(nl):
            pts, node, s = points_of(i)
            w = pts @ rot[i].T + pos[i]
            k = key_of(w)
            k, first = np.unique(k, return_index=True)
            keys.append(k); cells.append(np.full(len(k), i)); nodes.append(node[first]); ss.append(s[first])
        keys = np.concatenate(keys); order = np.argsort(keys, kind="stable")
        return keys[order], np.concatenate(cells)[order], np.concatenate(nodes)[order], np.concatenate(ss)[order]

    LD = table(lambda i: dpts[tid[i]], R)
    LA = table(lambda i: apts[AXON_KIND[types[i]]][aid[i]], Ra)
    print(f"labelled tables {len(LD[0])} dendrite voxels, {len(LA[0])} axon voxels")

    # putative synapses involving labelled cells
    put_rows = []  # (pre, post, voxelkey, post_node, post_s, pre_node)
    ld_set, la_set = LD[0], LA[0]
    # Both labelled tables are sorted. Avoid sorting the entire table again for
    # each of the ~54,000 queries. Duplicates are expanded below at each hit.
    def hits(table, query):
        i = np.searchsorted(table, query)
        return table[np.minimum(i, len(table) - 1)] == query

    lab_pos = pos[:nl]
    for i in range(n):
        if np.min(np.linalg.norm(lab_pos - pos[i], axis=1)) > 760:
            continue
        # i's axon onto labelled dendrites
        pts, node, s = apts[AXON_KIND[types[i]]][aid[i]]
        k = key_of(pts @ Ra[i].T + pos[i])
        k, first = np.unique(k, return_index=True)
        hit = hits(ld_set, k)
        if hit.any():
            for kk, an in zip(k[hit], node[first][hit]):
                a = np.searchsorted(ld_set, kk); b = np.searchsorted(ld_set, kk, side="right")
                for j in range(a, b):
                    post = LD[1][j]
                    if post != i:
                        put_rows.append((i, post, kk, LD[2][j], LD[3][j], an))
        # labelled axons onto i's dendrites (skip labelled posts: covered above)
        if i < nl:
            continue
        pts, node, s = dpts[tid[i]]
        k = key_of(pts @ R[i].T + pos[i])
        k, first = np.unique(k, return_index=True)
        hit = hits(la_set, k)
        if hit.any():
            for kk, dn, ds in zip(k[hit], node[first][hit], s[first][hit]):
                a = np.searchsorted(la_set, kk); b = np.searchsorted(la_set, kk, side="right")
                for j in range(a, b):
                    pre = LA[1][j]
                    put_rows.append((pre, i, kk, dn, ds, LA[2][j]))
        if i % 5000 == 0:
            print(f"  {i}/{n}  putative {len(put_rows)}  {time.time()-t0:.0f}s", flush=True)
    rows = np.array(put_rows, dtype=np.float64)
    # dedupe (pre, post, voxel)
    _, uniq = np.unique(rows[:, :3], axis=0, return_index=True)
    rows = rows[np.sort(uniq)]
    print(f"putative synapses {len(rows)} in {time.time()-t0:.0f}s")

    # pruning per connected pair
    prng = np.random.default_rng(SEED + 7)
    pre = rows[:, 0].astype(int); post = rows[:, 1].astype(int)
    keep = np.zeros(len(rows), bool)
    pair_order = np.lexsort((post, pre))
    rows_s = rows[pair_order]
    pre_s, post_s = pre[pair_order], post[pair_order]
    starts = np.flatnonzero(np.r_[True, (pre_s[1:] != pre_s[:-1]) | (post_s[1:] != post_s[:-1])])
    ends = np.r_[starts[1:], len(rows_s)]
    kept_idx = []
    for a, b in zip(starts, ends):
        rule = RULES.get((types[pre_s[a]], types[post_s[a]]))
        if rule is None:
            continue
        dist, f1, smax, mu2, a3 = rule
        idx = np.arange(a, b)
        if dist is not None:
            idx = idx[prng.random(len(idx)) < dist(rows_s[idx, 4])]
        idx = idx[prng.random(len(idx)) < f1]
        m = len(idx)
        if m == 0:
            continue
        p_soft = min(1.0, 2 * smax / ((1 + math.exp(-(m - smax) / 5)) * m))
        idx = idx[prng.random(len(idx)) < p_soft]
        m = len(idx)
        if m == 0:
            continue
        if prng.random() > 1 / (1 + math.exp(-8.0 / mu2 * (m - mu2))):
            continue
        if prng.random() > a3:
            continue
        kept_idx.extend(idx.tolist())
    kept = rows_s[np.array(kept_idx, int)]
    print(f"kept synapses {len(kept)}")

    report = validate(kept, rows_s, pos, types, nl, tpl, tid, axons, aid)
    pack(tpl, axons, kept, pos, types, quat, tid, aid, nl, report, Ra)
    print(f"done in {time.time()-t0:.0f}s")


def validate(kept, put, pos, types, nl, tpl, tid, axons, aid):
    """Connection probability for pairs within 50/100 um where the post is labelled (Snudda's statistic)."""
    rep = {}
    pre = kept[:, 0].astype(int); post = kept[:, 1].astype(int)
    pairs = {}
    for a, b in zip(pre, post):
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
    for (ta, tb) in [(D1, D1), (D2, D1), (D2, D2), (D1, D2), (PV, D1), (PV, D2), (CHAT, D1), (SST, D1)]:
        for R in (50, 100):
            conn = tot = 0
            syn = []
            for j in range(nl):
                if types[j] != tb:
                    continue
                d = np.linalg.norm(pos - pos[j], axis=1)
                cand = np.where((d < R) & (d > 0) & (types == ta))[0]
                tot += len(cand)
                for c in cand:
                    k = pairs.get((c, j), 0)
                    if k:
                        conn += 1; syn.append(k)
            if tot:
                rep[f"{TYPE_NAME[ta]}->{TYPE_NAME[tb]} p<{R}um"] = [round(conn / tot, 3), tot, round(float(np.mean(syn)), 2) if syn else 0]
    indeg = [int((post == j).sum()) for j in range(nl) if types[j] in (D1, D2)]
    outdeg = [int((pre == j).sum()) for j in range(nl) if types[j] in (D1, D2)]
    rep["SPN in-degree (median)"] = float(np.median(indeg))
    rep["SPN out-degree (median)"] = float(np.median(outdeg))
    alen = [float(np.linalg.norm(np.diff(axons[AXON_KIND[types[j]]][aid[j]].pos, axis=0), axis=1).sum()) for j in range(nl) if types[j] in (D1, D2)]
    dlen = [float(sum(np.linalg.norm(tpl[tid[j]]["tree"].pos[i] - tpl[tid[j]]["tree"].pos[p]) for i, p in enumerate(tpl[tid[j]]["tree"].parent) if p >= 0)) for j in range(nl) if types[j] in (D1, D2)]
    rep["SPN outputs per um axon"] = round(float(np.sum(outdeg) / np.sum(alen)), 4)
    rep["SPN inputs per um dendrite"] = round(float(np.sum(indeg) / np.sum(dlen)), 4)
    for k, v in rep.items():
        print(f"  {k}: {v}")
    return rep


def enc_tree(t: morph.Tree, step_q=8.0):
    """Delta-encode a DFS-ordered tree: per node parent offset (u16), dx dy dz (i8, 1/8 um), radius (u8, 1/64 um)."""
    q = np.round(t.pos * step_q).astype(np.int32)
    par = t.parent
    delta = np.where(par[:, None] >= 0, q - q[np.maximum(par, 0)], q)
    if np.abs(delta).max() > 127:
        bad = np.abs(delta).max(1) > 127
        raise ValueError(f"delta overflow in {t.name}: {np.where(bad)[0][:5]} {delta[bad][:3]}")
    off = np.where(par >= 0, np.arange(len(par)) - par, 0).astype(np.uint16)
    rad = np.clip(np.round(t.rad * 64), 1, 255).astype(np.uint8)
    return off.tobytes(), delta.astype(np.int8).tobytes(), rad.tobytes()


def pack(tpl, axons, kept, pos, types, quat, tid, aid, nl, report, Ra):
    blobs = []
    offset = 0

    def blob(b: bytes):
        nonlocal offset
        pad = (-len(b)) % 4
        blobs.append(b + b"\0" * pad)
        o = offset
        offset += len(b) + pad
        return [o, len(b)]

    head = {"version": 1, "units": "micrometre", "templates": [], "cells": [],
            "report": report, "licence": "Mixed: dendrites CC BY 4.0 (Park 2025, Yang lab) and CC BY-SA 4.0 (EBRAINS ChIN); MSN axons SEU-ALLEN (Peng 2021, terms of NeuroXiv); network data CC BY-SA 4.0",
            "credits": [
                "MSN, PV and SST dendrites: Park CS et al. (2025) Nat Neurosci 28:2628, doi:10.1038/s41593-025-02085-z, via NeuroMorpho.Org (RRID:SCR_002145; Tecuatl, Ljungquist & Ascoli 2024, doi:10.1096/fba.2024-00048), archive Yang_XW, CC BY 4.0",
                "ChIN dendrite: Hjorth J et al. (2020) PNAS 117:9554 / EBRAINS model a6458de3 (Dorst & Nylen, KG 10.25493/adrk-vjp), CC BY-SA 4.0",
                "MSN axons: SEU-ALLEN full reconstructions, Peng H et al. (2021) Nature 598:174, doi:10.1038/s41586-021-03941-1, via NeuroXiv; cropped to 400 um and smoothed",
                "Interneuron axons synthesised; positions and synapses: our build with the touch-detection and pruning method of Snudda (Hjorth et al. 2020, 2021). Network data derived from CC BY-SA morphologies: CC BY-SA 4.0",
            ]}
    for t in tpl:
        off, delta, rad = enc_tree(t["tree"])
        head["templates"].append(dict(name=t["name"], nmo=t["nmo"], kind=t["kind"], soma=round(t["soma_r"], 2),
                                      n=len(t["tree"].pos), parent=blob(off), delta=blob(delta), rad=blob(rad),
                                      licence=t["licence"]))
    pre = kept[:, 0].astype(int); post = kept[:, 1].astype(int)
    for i in range(nl):
        k = types[i]
        a = axons[AXON_KIND[k]][aid[i]]
        # stored world-aligned (soma at the origin): the axon has its own rotation
        a = morph.Tree(a.pos @ Ra[i].T, np.full(len(a.pos), 0.16), a.parent, a.s, a.axon, a.order, a.soma_radius, a.name)
        aoff, adelta, arad = enc_tree(a)
        # inputs: kept synapses with post == i
        m = post == i
        ins = kept[m]
        o = np.argsort(ins[:, 3], kind="stable")
        ins = ins[o]
        inp = np.zeros(len(ins), dtype=[("node", "<u2"), ("type", "u1"), ("partner", "u1")])
        inp["node"] = ins[:, 3]; inp["type"] = types[ins[:, 0].astype(int)]
        inp["partner"] = np.where(ins[:, 0] < nl, ins[:, 0], 255)
        m = pre == i
        outs = kept[m]
        o = np.argsort(outs[:, 5], kind="stable")
        outs = outs[o]
        out = np.zeros(len(outs), dtype=[("node", "<u2"), ("type", "u1"), ("partner", "u1")])
        out["node"] = outs[:, 5]; out["type"] = types[outs[:, 1].astype(int)]
        out["partner"] = np.where(outs[:, 1] < nl, outs[:, 1], 255)
        # pair the labelled-labelled synapses explicitly: (post cell, post node) per output
        mate = np.zeros(len(outs), dtype=[("node", "<u2")])
        mate["node"] = np.where(outs[:, 1] < nl, outs[:, 3], 0)
        head["cells"].append(dict(type=int(k), template=int(tid[i]), pos=[round(float(x), 2) for x in pos[i]],
                                  quat=[round(float(x), 5) for x in quat[i]], axon_n=len(a.pos),
                                  axon=[blob(aoff), blob(adelta)], inputs=blob(inp.tobytes()), n_in=len(inp),
                                  outputs=blob(out.tobytes()), mates=blob(mate.tobytes()), n_out=len(out)))
    js = json.dumps(head, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    raw = struct.pack("<4sI", b"SNC1", len(js)) + js + b"".join(blobs)
    gz = gzip.compress(raw, 9, mtime=0)
    OUT.write_bytes(gz)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(
        {k: v for k, v in head.items() if k not in ("cells", "templates", "nuclei")} | {
            "templates": [{k: v for k, v in t.items() if k in ("name", "nmo", "kind", "n", "licence")} for t in head["templates"]],
            "raw_bytes": len(raw), "gzip_bytes": len(gz)}, indent=1))
    print(f"wrote {len(raw)/1024:.0f} KB raw, {len(gz)/1024:.0f} KB gzip")


if __name__ == "__main__":
    main()
