"""SWC morphologies as trees of sections, resampled for the tissue engine.

Units are micrometres. Our own code (no Snudda or TREES code is used).
Reads only; downloaded SWC files are data, never executed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SOMA, AXON, DEND, APICAL = 1, 2, 3, 4


@dataclass
class Swc:
    xyz: np.ndarray  # (n,3)
    r: np.ndarray  # (n,)
    kind: np.ndarray  # (n,) SWC type
    parent: np.ndarray  # (n,) index or -1
    name: str = ""

    @property
    def soma(self) -> np.ndarray:
        m = self.kind == SOMA
        return self.xyz[m].mean(0) if m.any() else self.xyz[0]

    @property
    def soma_radius(self) -> float:
        m = self.kind == SOMA
        if not m.any():
            return 6.0
        c = self.soma
        spread = np.linalg.norm(self.xyz[m] - c, axis=1).max()
        return float(max(self.r[m].max(), spread, 4.0))


def load(path: str | Path) -> Swc:
    ids, rows = {}, []
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 7:
            continue
        i, t, x, y, z, r, par = int(p[0]), int(float(p[1])), *map(float, p[2:6]), int(float(p[6]))
        ids[i] = len(rows)
        rows.append((i, t, x, y, z, r, par))
    a = np.array([(x, y, z) for _, _, x, y, z, _, _ in rows])
    return Swc(
        xyz=a,
        r=np.array([r for *_, r, _ in rows]),
        kind=np.array([t for _, t, *_ in rows]),
        parent=np.array([ids.get(par, -1) for *_, par in rows]),
        name=Path(path).stem,
    )


@dataclass
class Section:
    """A run of points between forks. pts[0] is the parent's fork point (or the soma surface)."""

    pts: np.ndarray
    rad: np.ndarray
    kind: int
    parent: int  # index into the list of sections, -1 for a stem
    order: int = 0
    s0: float = 0.0  # path distance from the soma centre at pts[0]
    children: list[int] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.pts, axis=0), axis=1).sum())


def sections(swc: Swc, kinds=(DEND, APICAL, AXON)) -> list[Section]:
    n = len(swc.xyz)
    kids: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(swc.parent):
        if p >= 0:
            kids[p].append(i)
    centre = swc.soma
    out: list[Section] = []

    def walk(start: int, parent_sec: int, fork: np.ndarray, frad: float, order: int, s0: float):
        stack = [(start, parent_sec, fork, frad, order, s0)]
        while stack:
            i, ps, f, fr, o, base = stack.pop()
            k = swc.kind[i]
            idx = [i]
            while len(kids[idx[-1]]) == 1:
                idx.append(kids[idx[-1]][0])
            pts = np.vstack([f, swc.xyz[idx]])
            rad = np.concatenate([[fr], swc.r[idx]])
            sec = Section(pts, rad, int(k), ps, o, base)
            out.append(sec)
            me = len(out) - 1
            if ps >= 0:
                out[ps].children.append(me)
            end = idx[-1]
            for c in kids[end]:
                stack.append((c, me, swc.xyz[end], swc.r[end], o + 1, base + sec.length))

    for i in range(n):
        if swc.kind[i] == SOMA:
            continue
        p = swc.parent[i]
        if p >= 0 and swc.kind[p] != SOMA:
            continue
        if swc.kind[i] not in kinds:
            continue
        # Stems leave from the soma surface along their own initial heading.
        d = swc.xyz[i] - centre
        L = np.linalg.norm(d) or 1.0
        surf = centre + d / L * min(L, swc.soma_radius * 0.85)
        walk(i, -1, surf, swc.r[i], 0, float(np.linalg.norm(surf - centre)))
    # Keep only sections of requested kinds (children of filtered roots are already filtered).
    return [s for s in out if s.kind in kinds]


def resample(pts: np.ndarray, rad: np.ndarray, step: float, smooth: int = 0):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    pts, rad = pts[keep], rad[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    if L < 1e-6:
        return pts[:1].copy(), rad[:1].copy()
    m = max(1, int(round(L / step)))
    t = np.linspace(0, L, m + 1)
    out = np.stack([np.interp(t, s, pts[:, j]) for j in range(3)], 1)
    r = np.interp(t, s, rad)
    for _ in range(smooth):
        if len(out) > 2:
            out[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
    return out, r


@dataclass
class Tree:
    """Resampled morphology, soma at the origin. nodes are in depth-first order."""

    pos: np.ndarray  # (n,3)
    rad: np.ndarray
    parent: np.ndarray  # -1 for stem roots
    s: np.ndarray  # path distance from soma centre
    axon: np.ndarray  # bool
    order: np.ndarray
    soma_radius: float
    name: str = ""


def tree(swc: Swc, step=2.0, axon_step=None, smooth=1, zscale=1.0, kinds=(DEND, APICAL)) -> Tree:
    secs = sections(swc, kinds)
    c = swc.soma
    P, R, PAR, S, AX, ORD = [], [], [], [], [], []
    end_of: dict[int, int] = {}
    # depth-first: process sections so each child follows its parent's end
    order = []
    stack = [i for i, s in enumerate(secs) if s.parent < 0][::-1]
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(secs[i].children[::-1])
    for i in order:
        sec = secs[i]
        st = axon_step if (sec.kind == AXON and axon_step) else step
        pts, rad = resample(sec.pts - c, sec.rad, st, smooth)
        pts = pts * np.array([1, 1, zscale])
        if sec.parent < 0:
            par = -1
            base = float(np.linalg.norm(pts[0]))
            P.append(pts[0]); R.append(rad[0]); PAR.append(-1); S.append(base)
            AX.append(sec.kind == AXON); ORD.append(sec.order)
            par = len(P) - 1
        else:
            par = end_of[sec.parent]
            base = S[par]
        prev = pts[0]
        sacc = base
        for j in range(1, len(pts)):
            sacc += float(np.linalg.norm(pts[j] - prev))
            prev = pts[j]
            P.append(pts[j]); R.append(rad[j]); PAR.append(par); S.append(sacc)
            AX.append(sec.kind == AXON); ORD.append(sec.order)
            par = len(P) - 1
        end_of[i] = par
    return Tree(np.array(P).reshape(-1, 3), np.array(R, float), np.array(PAR, int), np.array(S, float),
                np.array(AX, bool), np.array(ORD, int),
                swc.soma_radius, swc.name)


# ---------------------------------------------------------------- metrics

def metrics(t: Tree, dend=True) -> dict:
    m = ~t.axon if dend else t.axon
    idx = np.where(m)[0]
    if len(idx) < 3:
        return {}
    pos = t.pos
    kids = np.zeros(len(pos), int)
    for i in idx:
        p = t.parent[i]
        if p >= 0:
            kids[p] += 1
    tips = idx[kids[idx] == 0]
    forks = idx[kids[idx] >= 2]
    stems = idx[t.parent[idx] < 0]
    seg = np.array([np.linalg.norm(pos[i] - pos[t.parent[i]]) if t.parent[i] >= 0 else 0 for i in idx])
    radial = np.linalg.norm(pos[idx], axis=1)
    ext = pos[idx].max(0) - pos[idx].min(0)
    # terminal section lengths: from tip back to the previous fork
    term = []
    for tp in tips:
        L, i = 0.0, tp
        while t.parent[i] >= 0 and kids[t.parent[i]] < 2:
            L += np.linalg.norm(pos[i] - pos[t.parent[i]]); i = t.parent[i]
        if t.parent[i] >= 0:
            L += np.linalg.norm(pos[i] - pos[t.parent[i]])
        term.append(L)
    # tortuosity: tip path / straight distance from soma
    tort = [t.s[i] / max(1e-6, np.linalg.norm(pos[i])) for i in tips]
    # persistence length from tangent correlation along root-to-tip paths, lags 10-60 um
    lp = persistence(t, tips)
    lpi = persistence(t, tips, intercept=True)
    # branch angle between daughters, directions at ~5 um
    ang = []
    for f in forks:
        ch = [i for i in idx if t.parent[i] == f]
        if len(ch) < 2:
            continue
        dirs = []
        for c in ch[:2]:
            j, L = c, 0.0
            while L < 5 and kids[j] == 1:
                nxt = [k for k in idx[idx > j][:40] if t.parent[k] == j]
                if not nxt:
                    break
                L += np.linalg.norm(pos[nxt[0]] - pos[j]); j = nxt[0]
            d = pos[j] - pos[f]
            dirs.append(d / (np.linalg.norm(d) or 1))
        ang.append(np.degrees(np.arccos(np.clip(np.dot(*dirs), -1, 1))))
    return dict(
        length=float(seg.sum()), stems=int(len(stems)), tips=int(len(tips)), forks=int(len(forks)),
        r95=float(np.percentile(radial, 95)), rmax=float(radial.max()),
        zxy=float(ext[2] / max(1e-6, 0.5 * (ext[0] + ext[1]))),
        fork_r_med=float(np.median(np.linalg.norm(pos[forks], axis=1))) if len(forks) else 0.0,
        forks_in50=float(np.mean(np.linalg.norm(pos[forks], axis=1) < 50)) if len(forks) else 0.0,
        term_med=float(np.median(term)), tort=float(np.median(tort)), lp=lp, lpi=lpi,
        angle=float(np.median(ang)) if ang else 0.0,
    )


def persistence(t: Tree, tips, ds=5.0, intercept=False) -> float:
    """Tangent correlation <cos> vs arc-length lag on 5-um resampled root-to-tip paths; fit exp(-s/Lp) on 10-60 um."""
    lags = np.arange(10, 61, 5)
    num = np.zeros(len(lags)); den = np.zeros(len(lags))
    for tp in tips:
        path = [tp]
        while t.parent[path[-1]] >= 0:
            path.append(t.parent[path[-1]])
        pts = t.pos[path[::-1]]
        if len(pts) < 4:
            continue
        rp, _ = resample(pts, np.zeros(len(pts)), ds)
        if len(rp) < 4:
            continue
        tan = np.diff(rp, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        for k, lag in enumerate(lags):
            g = int(round(lag / ds))
            if g >= len(tan):
                continue
            c = np.einsum("ij,ij->i", tan[:-g], tan[g:])
            num[k] += c.sum(); den[k] += len(c)
    ok = den > 0
    if ok.sum() < 3:
        return float("nan")
    corr = np.clip(num[ok] / den[ok], 1e-3, 1)
    # least squares through origin on -log(corr) = s / Lp
    x = lags[ok]; y = np.log(corr)
    if intercept:
        slope, _ = np.polyfit(x, y, 1)
        return float(-1 / slope) if slope < 0 else float("inf")
    return float((x * x).sum() / max(1e-9, -(x * y).sum()))
