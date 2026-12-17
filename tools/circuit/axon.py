"""Synthesised local axons, grown from published statistics. Striatal interneurons have no open
local-axon reconstructions at this scale; MSNs get real SEU-ALLEN axons in the build, and the MSN
walk here is the model for planted neurons (src/seed.ts):

MSN: main axon toward the pallidum plus local collaterals filling about the dendritic field
     (Wilson & Groves 1980); slice axons hold 50% of length within ~98 um and 90% within ~182 um,
     max radius ~260 um.
PV/FS: dense local plexus ~1.5-2x the dendritic field (Tepper 2010; Kawaguchi 1993).
ChIN: dense, wide, curlier plexus (Snudda models it as a cloud exp(-r/120 um)).
LTS: sparse, few branches running straight for hundreds of micrometres (Tepper 2010).
Thin (0.2-0.35 um drawn), fairly straight: worm-like chain with persistence length Lp.
"""
from __future__ import annotations

import numpy as np

import morph

PALLIDUM = np.array([0.30, 0.48, 0.82]) / np.linalg.norm([0.30, 0.48, 0.82])

KINDS = {
    #        primaries, Lp,   branch_mean, angle_deg, field_r (mean, sd), max_path, total_target
    # MSN: the build uses real SEU-ALLEN axons instead (build_circuit.seu_axons); this walk is the
    # model for the planted neuron (src/seed.ts uses the same numbers). Matched to 94
    # whole-brain MSN reconstructions: axon within 250 um of the soma median 3.4 mm (IQR 2.5-4.6),
    # r50 ~110 um. This walk gives 3.3 mm, r50 ~120 um (24 seeds).
    "msn": dict(prim=1, lp=200.0, branch=24.0, angle=60.0, field=(170.0, 35.0), path=300.0, total=2300.0, turn=0.015),
    "fs": dict(turn=0.05, prim=4, lp=110.0, branch=17.0, angle=65.0, field=(230.0, 30.0), path=420.0, total=14000.0),
    "chin": dict(turn=0.05, prim=3, lp=70.0, branch=21.0, angle=70.0, field=(290.0, 40.0), path=520.0, total=11000.0),
    "lts": dict(turn=0.03, prim=2, lp=650.0, branch=170.0, angle=55.0, field=(620.0, 80.0), path=900.0, total=3600.0),
}


def _perp(d, rng):
    p = rng.normal(size=3)
    p -= d * np.dot(p, d)
    return p / (np.linalg.norm(p) or 1)


def grow(kind: str, rng: np.random.Generator, soma_r=6.0, step=2.0, main_dir=PALLIDUM, main_len=700.0) -> morph.Tree:
    k = KINDS[kind]
    P, PAR, S, ORD = [], [], [], []
    sig = np.sqrt(step / k["lp"])  # per-step perpendicular kick (3D WLC: <cos> = exp(-s/Lp))
    tips = []
    total = 0.0

    def add(p, par, s, o):
        P.append(p); PAR.append(par); S.append(s); ORD.append(o)
        return len(P) - 1

    def new_tip(idx, d, o, main=False):
        R = max(80.0, rng.normal(*k["field"]))
        tips.append(dict(i=idx, d=d, o=o, main=main, next=S[idx] + max(6.0, rng.exponential(k["branch"])),
                         R=R, end=S[idx] + k["path"] * rng.uniform(0.6, 1.0)))

    # primaries leave the soma surface (MSN: one initial segment that becomes the main axon)
    for j in range(k["prim"]):
        if kind == "msn":
            d = main_dir + rng.normal(scale=0.55, size=3)
        else:
            d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        root = add(d * soma_r * 0.9, -1, soma_r * 0.9, 0)
        new_tip(root, d, 0, main=(kind == "msn"))

    # the MSN main axon is a long straight run that leaves the field; collaterals branch from it
    guard = 0
    while tips and guard < 200000:
        guard += 1
        t = tips.pop(0)
        i, d = t["i"], t["d"]
        while True:
            p = P[i]
            r = np.linalg.norm(p)
            if t["main"]:
                d = d + sig * 0.45 * _perp(d, rng) + 0.02 * (main_dir - d)
            else:
                d = d + sig * _perp(d, rng)
                if r > 0.72 * t["R"]:  # stay within the arborisation field: turn back gently
                    d = d - k["turn"] * (p / r) * (r / t["R"])
            d /= np.linalg.norm(d)
            q = p + d * step
            s = S[i] + step
            i = add(q, i, s, t["o"])
            total += step
            if t["main"]:
                if s > main_len:
                    break
                # collaterals arise from the main axon in its first ~200 um
                if s < 190 and rng.random() < step / 36.0:
                    cd = d * np.cos(np.radians(70)) + _perp(d, rng) * np.sin(np.radians(70))
                    new_tip(i, cd / np.linalg.norm(cd), t["o"] + 1)
                continue
            if s > t["end"] or np.linalg.norm(q) > t["R"] or total > k["total"] * 1.6:
                break
            if s >= t["next"] and total < k["total"]:
                a = np.radians(k["angle"] / 2 + rng.normal(scale=6))
                n = _perp(d, rng)
                for sign in (1, -1):
                    dd = d * np.cos(a) + sign * n * np.sin(a)
                    new_tip(i, dd / np.linalg.norm(dd), t["o"] + 1)
                break
    pos = np.array(P)
    # low-pass the walk so it reads as a smooth fibre rather than a jittered path
    par = np.array(PAR)
    for _ in range(2):
        nxt = pos.copy()
        kids = {}
        for c, pp in enumerate(par):
            kids.setdefault(pp, []).append(c)
        for c, pp in enumerate(par):
            ch = kids.get(c, [])
            if pp >= 0 and len(ch) == 1:
                nxt[c] = 0.25 * pos[pp] + 0.5 * pos[c] + 0.25 * pos[ch[0]]
        pos = nxt
    return morph.Tree(pos, np.full(len(pos), 0.15), par, np.array(S), np.ones(len(pos), bool), np.array(ORD),
                      soma_r, kind + "-axon")


def stats(t: morph.Tree) -> dict:
    seg = np.array([np.linalg.norm(t.pos[i] - t.pos[t.parent[i]]) if t.parent[i] >= 0 else 0 for i in range(len(t.pos))])
    r = np.linalg.norm(t.pos, axis=1)
    order = np.argsort(r)
    cum = np.cumsum(seg[order]) / max(1e-9, seg.sum())
    within = lambda R: float(seg[r <= R].sum())
    return dict(total=float(seg.sum()), in250=within(250), r50=float(r[order][np.searchsorted(cum, 0.5)]),
                r90=float(r[order][np.searchsorted(cum, 0.9)]), rmax_local=float(np.percentile(r[r < 400], 99)) if (r < 400).any() else 0)
