/** Real cells for the field: dendrites from the shipped reconstructions, axons from the offline
 * build, spines and puncta at measured densities. Everything is in the cell's frame (soma at the
 * origin, micrometres); the objective adds the soma position. */
import { makeRng, type Rng } from './rng';
import { SOMA_NODE, rotation, type Circuit, type CellRecord, type Contact, type Morph, type Template } from './data';
import {
  Neuron,
  Label,
  Kind,
  type Branch,
  type Node,
  type V,
  v,
  plus,
  sub,
  unit,
  mix,
  sat,
  side,
  rod,
  bead,
  randomDir,
} from './specimen';

/** Build type codes (tools/circuit) to dyes. */
export const LABEL_OF: Record<number, Label> = { 0: Label.D1, 1: Label.D2, 2: Label.ChAT, 3: Label.PV, 9: Label.SST };
export const spiny = (l: Label) => l === Label.D1 || l === Label.D2;

function posed(m: Morph, R?: number[]): V[] {
  const out: V[] = new Array(m.n);
  for (let i = 0; i < m.n; i++) {
    const x = m.pos[3 * i],
      y = m.pos[3 * i + 1],
      z = m.pos[3 * i + 2];
    out[i] = R
      ? v(R[0] * x + R[1] * y + R[2] * z, R[3] * x + R[4] * y + R[5] * z, R[6] * x + R[7] * y + R[8] * z)
      : v(x, y, z);
  }
  return out;
}

/** Unbranched sections of a DFS-ordered tree. Section nodes[0] is the fork it leaves (or the stem
 * root); `at[i]` is the Node of tree node i. */
export function sections(m: Morph, P: V[], axon: boolean, extraRad = (_s: number) => 0) {
  const kids = new Uint16Array(m.n);
  for (let i = 0; i < m.n; i++) if (m.parent[i] >= 0) kids[m.parent[i]]++;
  const branches: Branch[] = [];
  const own: Branch[] = new Array(m.n);
  const at: Node[] = new Array(m.n);
  for (let i = 0; i < m.n; i++) {
    const p = m.parent[i];
    const dir = p < 0 ? unit(P[i]) : unit(sub(P[i], P[p]));
    const node: Node = { p: P[i], s: m.s[i], rad: m.rad[i] + extraRad(m.s[i]), dir };
    at[i] = node;
    if (p < 0 || kids[p] > 1) {
      const b: Branch = { s0: p < 0 ? 0 : m.s[p], nodes: p < 0 ? [node] : [at[p], node], axon, terminal: false };
      branches.push(b);
      own[i] = b;
    } else {
      own[i] = own[p];
      own[i].nodes.push(node);
    }
    if (!kids[i]) own[i].terminal = true;
  }
  return { branches, at };
}

export type Anchor = Neuron & { record?: CellRecord; dend: Node[]; axonAt: Node[]; template: Template };

/** Soma-to-stem taper cone, so stems leave the soma as one surface. */
const neck = (radius: number) => (s: number) => radius * 0.28 * Math.exp(-Math.max(0, s - radius * 0.72) * 0.33);

/** Shaft rods with a slow brightness drift (labelling is never perfectly even). */
function shafts(c: Neuron, bs: Branch[], r: Rng, kind: Kind, power: number) {
  for (const b of bs) {
    let lum = r.range(0.56, 1.06);
    for (let j = 1; j < b.nodes.length; j++) {
      const a = b.nodes[j - 1],
        n = b.nodes[j];
      lum = 0.66 * lum + 0.34 * r.range(0.32, 1.31);
      const fade = kind === Kind.Axon ? 1 : (1.04 - 0.17 * sat(n.s / 210)) * sat((n.s - c.radius * 0.45) / 5);
      rod(c.rods, a.p, n.p, a.rad, n.rad, c.label, lum * power * fade, n.s, kind);
    }
  }
}

/** Spines on SPN dendrites: none on the first ~20 um of each stem, rising to ~1 per um by ~50 um
 * (what a light microscope resolves of the real 1-2 per um). Stem + head; a fifth blink in and out. */
export function spines(c: Neuron, bs: Branch[], r: Rng, density = 1.0) {
  for (const b of bs) {
    for (let j = 1; j < b.nodes.length; j++) {
      const a = b.nodes[j - 1],
        n = b.nodes[j];
      const from = n.s - c.radius;
      const d = density * sat((from - 18) / 28) * (0.82 + 0.18 * Math.sin(0.11 * n.s + j));
      const len = Math.hypot(n.p.x - a.p.x, n.p.y - a.p.y, n.p.z - a.p.z);
      const count = r.poisson(d * len);
      for (let k = 0; k < count; k++) spine(c, a, n, r);
    }
  }
}

export function spine(c: Neuron, a: Node, b: Node, r: Rng, life?: number) {
  const p = mix(a.p, b.p, r()),
    d = unit(plus(side(b.dir, r), b.dir, r.range(-0.5, 0.5)));
  const head = plus(p, d, a.rad + r.range(0.42, 1.67)),
    rad = r.range(0.18, 0.41);
  const label = r.chance(0.12) ? Label.Protein : c.label;
  const phase = r(),
    turn = life ?? (r.chance(0.2) ? -r() - 0.01 : 0);
  rod(c.rods, p, head, 0.12, 0.095, c.label, 0.84, b.s, Kind.Spine, phase, turn);
  rod(c.rods, p, head, rad, rad, label, r.range(0.64, 1.1), b.s, Kind.NewSpine, phase, turn);
  // Tagged PSD-95 sits inside the head, on the side facing the bouton. In vivo about 78% of spines
  // carry a resolvable cluster (Villa et al. 2016); cluster size and brightness are log-normal.
  if (r.chance(0.78))
    rod(c.rods, p, plus(head, d, 0.45 * rad), 0, Math.min(0.24, r.lognormal(0.13, 0.25)), Label.PSD,
      Math.min(1.6, r.lognormal(0.55, 0.5)), b.s, Kind.NewSpine, phase, turn);
}

/** Aspiny interneuron dendrites are varicose. */
function varicose(c: Neuron, bs: Branch[], r: Rng) {
  for (const b of bs)
    for (let j = 1; j < b.nodes.length; j++) {
      const n = b.nodes[j];
      if (n.s < c.radius + 10 || !r.chance(0.1)) continue;
      // A swelling, not a ball: on thick proximal dendrites it adds well under a micrometre.
      bead(c.rods, n.p, Math.min(n.rad * r.range(1.08, 1.48), n.rad + 0.28), c.label, r.range(0.23, 0.52), n.s);
    }
}

/** A punctum on the surface of a dendrite node or the soma. */
export function surface(c: Neuron, n: Node | undefined, r: Rng, toward?: V) {
  if (!n) {
    const d = toward ? unit(toward) : randomDir(r);
    return plus(v(), d, c.radius * 0.92);
  }
  const d = toward ? unit(plus(sub(toward, n.p), side(n.dir, r), 0.15)) : side(n.dir, r);
  return plus(n.p, d, n.rad + 0.2);
}

/** A labelled cell from the circuit: real dendrite, its own local axon, real contacts. */
export function anchor(t: Template, record: CellRecord, origin: V, live = true): Anchor {
  const label = LABEL_OF[record.type];
  const seed = 1000 + record.index * 37;
  const c = new Neuron(plus(record.pos, origin), label, seed, t.soma) as Anchor;
  c.record = record;
  c.template = t;
  const r = makeRng(seed * 13 + 5);
  const R = rotation(record.quat);
  const P = posed(t, R);
  const dend = sections(t, P, false, neck(t.soma));
  c.dend = dend.at;
  // Expression varies between infected cells. The same gain follows each arbor out
  // of the focal window and back in; it does not depend on the screen position.
  const expression = makeRng(seed * 41).range(0.61, 1.13) * (label === Label.ChAT ? 0.33 : spiny(label) ? 1 : 0.72);
  bead(c.rods, v(), c.radius, label, 1, 0, Kind.Body, r() * 60);
  shafts(c, dend.branches, r, Kind.Shaft, label === Label.ChAT ? 0.54 : 1);
  if (spiny(label)) spines(c, dend.branches, r);
  else varicose(c, dend.branches, r);
  c.branches.push(...dend.branches);
  // Axon (world-aligned in the file). MSN collaterals are thin; the main axon a little thicker.
  const A = posed(record.axon);
  for (let i = 0; i < record.axon.n; i++)
    record.axon.rad[i] = label === Label.ChAT ? 0.2 : spiny(label) && record.axon.s[i] < 40 ? 0.34 : 0.23;
  const ax = sections(record.axon, A, true);
  c.axonAt = ax.at;
  c.branches.push(...ax.branches);
  shafts(c, ax.branches, r, Kind.Axon, spiny(label) ? 0.75 : 0.54);
  // Boutons at real output contacts. A fast-spiking arbor carries thousands; past ~700 a sample is
  // drawn so it reads as a plexus rather than glitter. Contacts onto drawn cells are links (wire()).
  const keep = Math.min(1, 700 / Math.max(1, record.outputs.length));
  for (const o of record.outputs) {
    const n = ax.at[o.node];
    if (n && r.chance(keep)) bead(c.rods, n.p, r.range(0.32, 0.55), label, r.range(0.49, 0.73), n.s, Kind.Axon);
  }
  const swell = spiny(label) ? 0.06 : 0.03;
  for (const b of ax.branches)
    for (let j = 1; j < b.nodes.length; j += 1) {
      if (!r.chance(swell)) continue;
      const n = b.nodes[j];
      bead(c.rods, n.p, r.range(0.3, 0.48), label, r.range(0.35, 0.6), n.s, Kind.Axon);
    }
  for (let i = 9; i < c.rods.length; i += 16) c.rods[i] *= expression;
  if (live) c.plasticSites();
  return c;
}

/** GABAergic inputs from cells we do not draw: a tagged gephyrin cluster on the post side, at the
 * membrane. Cholinergic contacts have no postsynaptic scaffold to tag; excitatory PSD-95 is in the spines. */
export function puncta(c: Anchor, inputs: Contact[], shown: (partner: number) => boolean) {
  const r = makeRng(c.seed * 7 + 3);
  for (const i of inputs) {
    if (i.partner !== 255 && shown(i.partner)) continue;
    if (i.type === 2) continue;
    const n = i.node === SOMA_NODE ? undefined : c.dend[i.node];
    const p = n ? plus(n.p, side(n.dir, r), n.rad + 0.05) : surface(c, n, r);
    bead(c.rods, p, Math.min(0.28, r.lognormal(0.16, 0.25)), Label.Contact, Math.min(1.6, r.lognormal(0.5, 0.5)), n?.s ?? 0);
  }
}

type Layout = 'desktop' | 'tablet' | 'phone' | 'band';

/** Translate the entire volume, never individual cells. Keep nearby off-camera cells:
 * a tree entering from outside the frame may share contacts with one inside it. */
export function compose(circuit: Circuit, kind: Layout, W: number, H: number, live = true) {
  const first = circuit.cells[0].pos;
  const origin = kind === 'band' ? v(0.819 * W - first.x, 0.32 * H - first.y)
    : kind === 'phone' ? v(W / 2 - 22, H / 2 - 32) : v(W / 2 - 17, H / 2 + 14);
  const margin = kind === 'band' ? 40 : kind === 'phone' ? 76 : 110;
  const byIndex = new Map<number, Anchor>();
  const cells: Anchor[] = [];
  for (const rec of circuit.cells) {
    const p = plus(rec.pos, origin);
    if (Math.hypot(Math.max(0, -p.x, p.x - W), Math.max(0, -p.y, p.y - H)) > margin) continue;
    const c = anchor(circuit.templates[rec.template], rec, origin, live);
    byIndex.set(rec.index, c);
    cells.push(c);
  }
  return { cells, byIndex, origin };
}
