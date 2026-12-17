/** Coordinates are micrometres. z=0 is the objective's waist, +z away from the eye.
 * Every point, even a spine head, carries its own z. The seed fixes the initial
 * arbor; the living tips have independent clocks and their own random stream. */
import { makeRng, type Rng } from './rng';

export type V = { x: number; y: number; z: number };
export const v = (x = 0, y = 0, z = 0): V => ({ x, y, z });
export const plus = (a: V, b: V, k = 1) => v(a.x + k * b.x, a.y + k * b.y, a.z + k * b.z);
export const sub = (a: V, b: V) => plus(a, b, -1);
export const mag = (a: V) => Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
export const dist = (a: V, b: V) => mag(sub(a, b));
export const mix = (a: V, b: V, k: number) => plus(a, sub(b, a), k);
export const unit = (a: V) => plus(v(), a, 1 / (mag(a) || 1));
export const sat = (x: number) => Math.min(1, Math.max(0, x));
export const randomDir = (r: Rng) => unit(v(r.normal(), r.normal(), r.normal()));
export function side(d: V, r: Rng) {
  const p = randomDir(r);
  return unit(plus(p, d, -(p.x * d.x + p.y * d.y + p.z * d.z)));
}
const STEP = 2;
export const enum Label {
  D1,
  D2,
  ChAT,
  PV,
  DA,
  PSD,
  Protein,
  Contact,
  Plastic,
  SST,
}
export const enum Kind {
  Shaft,
  Body,
  Spine,
  Axon,
  Granule,
  NewSpine,
  Vesicle,
  Nucleus,
}
/** CSS pixels per micrometre. Portrait is a narrower view into the same volume. */
export const fieldScale = (w: number) => w < 760 ? Math.max(2.25, Math.min(3, w / 162)) : Math.min(6.4, Math.max(2.9, w / 377));
export type Node = { p: V; s: number; rad: number; dir: V };
export type Branch = { s0: number; nodes: Node[]; axon: boolean; terminal: boolean };
export type Rods = number[];
// A pair of endpoints + optical/mechanical attributes; directly uploadable.
export function rod(
  buf: Rods,
  a: V,
  b: V,
  ra: number,
  rb: number,
  label: Label,
  power: number,
  s: number,
  kind = Kind.Shaft,
  phase = 0,
  life = 0,
) {
  buf.push(
    a.x,
    a.y,
    a.z,
    ra,
    b.x,
    b.y,
    b.z,
    rb,
    label,
    power,
    s,
    kind,
    phase,
    life,
    (kind === Kind.Shaft || kind === Kind.Axon) && s > 0 ? dist(a, b) : 0,
    0,
  );
}
export function bead(
  buf: Rods,
  p: V,
  r: number,
  label: Label,
  power: number,
  s: number,
  kind = Kind.Granule,
  phase = 0,
  life = 0,
) {
  rod(buf, p, p, r, r, label, power, s, kind, phase, life);
}
/** A cell drawn from real geometry (anchors) or grown live (seedlings). Branches are unbranched
 * sections in the cell's own frame, soma at the origin; `s` is path distance from the soma centre. */
export class Neuron {
  branches: Branch[] = [];
  p = { step: STEP };
  rods: Rods = [];
  rng: Rng;
  target: V;
  trailing: V;
  distal: V;
  // A slow bias in the distal arbor is the sum of tensions at real contacts.
  pull = v();
  tension = v();
  moving = false;
  /** Seedlings can be carried until they wire in; anchors never move. */
  movable = false;
  constructor(
    public pos: V,
    public label: Label,
    public seed: number,
    public radius: number,
  ) {
    this.target = this.trailing = this.distal = pos;
    this.rng = makeRng(seed);
  }
  // Extra filopodia have an induction threshold, a neck and a birth site.
  // Use a separate stream so response strength never changes the basal tree.
  plasticSites() {
    if (this.label >= Label.ChAT) return;
    const r = makeRng(this.seed * 277 + 91);
    for (const b of this.branches) {
      if (b.axon) continue;
      for (let j = 1; j < b.nodes.length; j++) {
        const n = b.nodes[j];
        if (n.s < 30 || !r.chance(0.2)) continue;
        const p = mix(b.nodes[j - 1].p, n.p, r());
        const d = unit(plus(side(n.dir, r), n.dir, r.range(-0.65, 0.65)));
        const head = plus(p, d, n.rad + r.range(1.37, 4.53));
        const rad = r.range(0.28, 0.69),
          life = 0.16 + r() ** 1.4 * 2.83;
        const label = r.chance(0.75) ? Label.Plastic : Label.Protein;
        rod(this.rods, p, head, 0.16, 0.12, label, 0.84, n.s, Kind.Spine, 0, life);
        rod(this.rods, p, head, rad, rad, label, 1.31, n.s, Kind.NewSpine, 0, life);
      }
    }
  }
  // Same delay as in the objective vertex program. A carried arbor lags
  // progressively with cable length. No spring, inertia or return-to-origin.
  world(n: Node) {
    const t = sat((n.s - 6) / 134);
    return plus(
      n.p,
      mix(mix(this.pos, this.trailing, t), mix(this.trailing, plus(this.distal, this.pull), t), t),
    );
  }
  carry(dt: number) {
    if (!this.moving) return;
    const follow = (from: V, to: V, t: number) =>
      mix(from, to, Math.min(1 - Math.exp(-dt / t), (dt * 440) / (dist(from, to) || 1)));
    this.pos = follow(this.pos, this.target, 0.084);
    this.trailing = follow(this.trailing, this.pos, 0.081);
    this.distal = follow(this.distal, this.trailing, 0.147);
    if (
      dist(this.distal, this.target) + dist(this.pos, this.target) + dist(this.trailing, this.target) <
      0.018
    ) {
      this.pos = this.trailing = this.distal = this.target;
      this.moving = false;
    }
  }
}

/** Sparse wandering fibres; varicosities sit on the fibre, not in screen space. */
export function plexus(w: number, h: number, r: Rng) {
  const buf: Rods = [];
  for (let i = 0; i < (w * h) / 1480; i++) {
    let p = v(r.range(-80, w + 80), r.range(-80, h + 80), r.range(-145, 145)),
      d = randomDir(r);
    for (let j = 0; j < 97; j++) {
      d = unit(plus(d, randomDir(r), 0.48));
      const q = plus(p, d, r.range(3, 5));
      // GCaMP6f is the bright scarce label; the dopamine plexus stays a fine, dim mesh.
      rod(buf, p, q, 0.17, 0.17, Label.DA, r.range(0.14, 0.44), 0, Kind.Axon);
      if (r.chance(0.43)) bead(buf, q, r.range(0.22, 0.51), Label.DA, r.range(0.14, 0.34), 0);
      p = q;
    }
  }
  return buf;
}
