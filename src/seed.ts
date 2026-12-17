/** A neuron planted by a click. Its arbor is planned in its own frame at the moment of planting
 * and revealed at growth-cone speed, so it can be carried while young without regrowing.
 *
 * Dendrites: 3-6 stems; each section either forks (Y-fork ~65 degrees) after a short internal
 * length or runs on as a terminal section, with fork probability falling by order. Lengths and
 * probabilities are fitted to the 224 Dendritome ACB cells (tools/circuit/survey.py: median 4
 * stems, 17 tips, 1.7 mm, first fork ~10 um, 80% of forks within 50 um, terminal sections ~80 um,
 * r95 ~123 um). Headings: persistence plus attraction toward a space-colonization cloud whose
 * density follows the anchor axons nearby (Runions 2007), so the cell grows where it can wire.
 * Axon: the build's MSN axon walk (tools/circuit/axon.py): main axon toward the pallidum,
 * collaterals over the dendritic field.
 * Wiring: Snudda's touch test (shared 3 um voxel) against the drawn anchors, as each segment is
 * laid, then Snudda's pruning run incrementally (see Pair). */
import { makeRng, type Rng } from './rng';
import { Neuron, Label, Kind, type Node, type V, type Rods, v, plus, sub, unit, mix, mag, dist, sat, side, rod, bead, randomDir } from './specimen';
import { sections, spine } from './anchor';

const VOXEL = 3;
export const vkey = (x: number, y: number, z: number) =>
  ((Math.floor(x / VOXEL) + 2048) * 4096 + Math.floor(y / VOXEL) + 2048) * 4096 + Math.floor(z / VOXEL) + 2048;

/** Snudda pruning, with the parameters of the published striatal network (Hjorth et al. 2020), by build
 * type code: [distance rule, f1, softMax, mu2, a3].
 * Distance rule: 'distal' 1-exp(-(0.4d/60)^2), 'proximal' exp(-(0.5d/60)^2), d = path distance on the post cell. */
type Rule = [rule: 'distal' | 'nac' | 'proximal' | null, f1: number, softMax: number, mu2: number, a3: number];
// SPN->SPN refit for our geometry exactly as in tools/circuit/build_circuit.py (distances x1.3, f1 x2.6, mu2 2).
const RULES: Record<string, Rule> = {
  '0-0': ['nac', 0.988, 3, 2, 1],
  '0-1': ['nac', 0.52, 3, 2, 1],
  '1-0': ['nac', 0.78, 4, 2, 1],
  '1-1': ['nac', 1, 4, 2, 1],
  '3-0': ['proximal', 0.5, 5, 2, 1],
  '3-1': ['proximal', 0.5, 5, 2, 0.9],
  '2-0': [null, 0.5, 10, 15, 0.1],
  '2-1': [null, 0.5, 10, 10, 0.1],
  '9-0': ['distal', 1, 15, 3, 0.3],
  '9-1': ['distal', 1, 15, 3, 0.3],
};
const TAPER_S = [0, 10, 25, 50, 100, 150, 400];
const TAPER_R = [1.06, 0.92, 0.7, 0.6, 0.53, 0.49, 0.46];
function taper(s: number) {
  for (let i = 1; i < TAPER_S.length; i++)
    if (s <= TAPER_S[i]) return mix(v(TAPER_R[i - 1]), v(TAPER_R[i]), (s - TAPER_S[i - 1]) / (TAPER_S[i] - TAPER_S[i - 1])).x;
  return 0.46;
}
const MAIN_DIR = unit(v(0.36, 0.5, 0.79));
const BRANCH = 24,
  FIELD = 170,
  PATH = 300,
  TOTAL = 2300;

type Plan = { p: V; parent: number; s: number; rad: number; t: number; axon: boolean };
type Spine = { a: number; b: number; t: number; seed: number };
type Mark = { node: number; t: number; bouton: boolean };

/** The touch hashes of the drawn anchors (world coordinates). */
export type Hash = Map<number, number[]>; // voxel -> [cell, node, s] triples

export type Candidate = { pre: Neuron; post: Neuron; preNode: Node; postNode: Node; s: number; at: V };
/** Snudda's per-pair pruning, run incrementally: distance rule and f1 per putative synapse, softMax
 * on the running count, and the mu2 sigmoid as one uniform draw u per pair: the pair connects once
 * S(m) >= u, which gives exactly P(connect | final m) = S(m). */
type Pair = { rule: Rule; u: number; keep: boolean; m: number; accepted: Candidate[]; connected: boolean };

export class Seedling extends Neuron {
  plan: Plan[] = [];
  at: Node[] = [];
  private spines: Spine[] = [];
  private marks: Mark[] = [];
  private kids: number[][] = [];
  clock = 0;
  end = 0;
  done = false;
  type: number;
  locked = false;
  ghosts = 0;
  private emitted = new Set<number>();
  private scanned = 0;
  private order: number[] = [];
  private pairs = new Map<string, Pair>();
  private seen = new Set<string>();
  private random: Rng;
  constructor(pos: V, type: number, seed: number, field: (p: V) => number, rates: { inPerUm: number; outPerUm: number }) {
    const r = makeRng(seed);
    super(pos, type === 0 ? Label.D1 : Label.D2, seed, r.range(6, 7.4));
    this.type = type;
    this.movable = true;
    this.random = makeRng(seed * 31 + 7);
    this.dendrites(r, field);
    this.axon(r);
    const kids: number[][] = this.plan.map(() => []);
    this.plan.forEach((n, i) => n.parent >= 0 && kids[n.parent].push(i));
    this.kids = kids;
    this.end = Math.max(...this.plan.map((n) => n.t));
    // Spines and population contacts are drawn per node now so growth never reseeds them.
    for (let i = 1; i < this.plan.length; i++) {
      const n = this.plan[i],
        a = n.parent;
      if (a < 0) continue;
      const len = dist(n.p, this.plan[a].p);
      if (!n.axon) {
        const d = 1.0 * sat((n.s - this.radius - 18) / 28);
        for (let k = r.poisson(d * len); k > 0; k--) this.spines.push({ a, b: i, t: n.t + r.range(1.2, 3.4), seed: r() * 1e6 });
        if (r.chance(rates.inPerUm * len)) this.marks.push({ node: i, t: n.t + r.range(2, 5), bouton: false });
      } else if (r.chance(rates.outPerUm * len)) this.marks.push({ node: i, t: n.t + 0.2, bouton: true });
    }
    this.order = this.plan.map((_, i) => i).sort((a, b) => this.plan[a].t - this.plan[b].t);
    this.sectionize();
  }

  private add(p: V, parent: number, s: number, t: number, axon: boolean) {
    this.plan.push({ p, parent, s, rad: axon ? (s < 40 ? 0.34 : 0.23) : taper(Math.max(0, s - this.radius)) * (0.9 + 0.2 * this.rng()), t, axon });
    return this.plan.length - 1;
  }

  private dendrites(r: Rng, field: (p: V) => number) {
    const R = this.radius,
      reach = r.normal() * 16 + 148;
    // Space-colonization cloud, denser where anchor axons are.
    const cloud: V[] = [];
    while (cloud.length < 520) {
      const p = plus(v(), randomDir(r), 170 * Math.cbrt(r()));
      if (r() < 0.3 + 0.7 * field(p)) cloud.push(p);
    }
    const alive = cloud.map(() => true);
    // Stems spread over the sphere: best of several candidates each.
    const stems = r() < 0.12 ? 3 : r() < 0.43 ? 4 : r() < 0.79 ? 5 : 6;
    const dirs: V[] = [];
    for (let k = 0; k < stems; k++) {
      let best = v(1),
        score = -Infinity;
      for (let c = 0; c < 24; c++) {
        const d = randomDir(r);
        const near = dirs.reduce((m, e) => Math.max(m, d.x * e.x + d.y * e.y + d.z * e.z), -1);
        if (-near > score) {
          score = -near;
          best = d;
        }
      }
      dirs.push(best);
    }
    const FORK = [0.9, 0.65, 0.4, 0.2, 0.05];
    type Tip = { i: number; d: V; order: number; left: number; fork: boolean; speed: number; wait: number; own: number[] };
    // Self-avoidance: branches of one cell keep apart (dendrites tile their own field).
    const grid = new Map<number, number[]>();
    const near = (p: V) => {
      const out: number[] = [];
      const cx = Math.floor(p.x / 7), cy = Math.floor(p.y / 7), cz = Math.floor(p.z / 7);
      for (let x = -1; x <= 1; x++)
        for (let y = -1; y <= 1; y++)
          for (let z = -1; z <= 1; z++) {
            const list = grid.get(((cx + x + 512) * 1024 + cy + y + 512) * 1024 + cz + z + 512);
            if (list) out.push(...list);
          }
      return out;
    };
    const index = (i: number) => {
      const p = this.plan[i].p;
      const k = ((Math.floor(p.x / 7) + 512) * 1024 + Math.floor(p.y / 7) + 512) * 1024 + Math.floor(p.z / 7) + 512;
      let list = grid.get(k);
      if (!list) grid.set(k, (list = []));
      list.push(i);
    };
    const section = (i: number, d: V, order: number, wait: number): Tip => {
      const fork = order < FORK.length && r() < FORK[order];
      const left = fork
        ? Math.max(4, order === 0 ? r.lognormal(9, 0.35) : r.lognormal(15, 0.55))
        : Math.min(170, Math.max(20, r.lognormal(78, 0.38)));
      return { i, d, order, left, fork, speed: r.range(0.62, 1), wait, own: [i] };
    };
    let tips: Tip[] = dirs.map((d) => section(this.add(plus(v(), d, R * 0.85), -1, R * 0.85, 0.35, false), d, 0, r.range(0, 0.5)));
    const dt = 2 / 26; // seconds per 2 um step at full speed
    for (let iter = 0, time = 0.35; tips.length && iter < 4000; iter++, time += dt) {
      const next: Tip[] = [];
      for (const tip of tips) {
        if (tip.wait > 0) {
          tip.wait -= dt;
          next.push(tip);
          continue;
        }
        if (r() > tip.speed) {
          next.push(tip);
          continue;
        }
        const n = this.plan[tip.i];
        // Attraction: mean direction to live cloud points within 32 um.
        let pull = v();
        for (let k = 0; k < cloud.length; k++) {
          if (!alive[k]) continue;
          const e = sub(cloud[k], n.p),
            m = mag(e);
          if (m < 7) alive[k] = false;
          else if (m < 32) pull = plus(pull, e, 1 / m);
        }
        let push = v();
        for (const j of near(n.p)) {
          if (tip.own.includes(j)) continue;
          const e = sub(n.p, this.plan[j].p),
            m = mag(e);
          if (m > 0.01 && m < 7) push = plus(push, e, (1 - m / 7) / m);
        }
        const out = unit(n.p);
        let d = unit(plus(plus(plus(plus(tip.d, randomDir(r), 0.25), out, 0.035), unit(pull), mag(pull) > 0 ? 0.05 : 0), push, 0.13));
        const p = plus(n.p, d, 2);
        tip.i = this.add(p, tip.i, n.s + 2, time, false);
        index(tip.i);
        tip.own.push(tip.i);
        if (tip.own.length > 8) tip.own.shift();
        tip.d = d;
        tip.left -= 2;
        if (mag(p) > reach) continue; // left the field
        if (tip.left > 0) {
          next.push(tip);
          continue;
        }
        if (!tip.fork) continue;
        const half = ((r.normal() * 6 + 34) * Math.PI) / 180,
          share = r.range(0.35, 0.65),
          normal = side(d, r);
        for (const a of [half * 2 * share, -half * 2 * (1 - share)]) {
          d = unit(plus(plus(v(), tip.d, Math.cos(a)), normal, Math.sin(a)));
          next.push(section(tip.i, d, tip.order + 1, r.range(0.15, 0.4)));
        }
      }
      tips = next;
    }
  }

  private axon(r: Rng) {
    // Matched to the real SEU-ALLEN striatal axons (94 cells): local collateral ~3.4 mm within 250 um,
    // r50 ~110 um, r90 ~200 um; Lp 200 um; main axon toward the pallidum.
    const R = this.radius,
      lp = 200,
      sig = Math.sqrt(2 / lp);
    const perp = (d: V) => side(d, r);
    type Tip = { i: number; d: V; main: boolean; next: number; F: number; end: number; speed: number };
    let total = 0;
    const tip = (i: number, d: V, main = false): Tip => ({
      i,
      d,
      main,
      next: this.plan[i].s + Math.max(6, -Math.log(1 - r()) * BRANCH),
      F: Math.max(90, r.normal() * 35 + FIELD),
      end: this.plan[i].s + PATH * r.range(0.6, 1),
      speed: main ? 1 : r.range(0.55, 0.9),
    });
    let d0 = unit(plus(MAIN_DIR, v(r.normal(), r.normal(), r.normal()), 0.3));
    let tips: Tip[] = [tip(this.add(plus(v(), d0, R * 0.9), -1, R * 0.9, 0.9, true), d0, true)];
    const dt = 2 / 44;
    for (let iter = 0, time = 0.9; tips.length && iter < 6000; iter++, time += dt) {
      const next: Tip[] = [];
      for (const t of tips) {
        if (r() > t.speed) {
          next.push(t);
          continue;
        }
        const n = this.plan[t.i],
          rr = mag(n.p);
        let d = t.d;
        if (t.main) d = unit(plus(plus(d, perp(d), sig * 0.45), sub(MAIN_DIR, d), 0.02));
        else {
          d = plus(d, perp(d), sig);
          if (rr > 0.72 * t.F) d = plus(d, n.p, (-0.015 / rr) * (rr / t.F));
          d = unit(d);
        }
        const p = plus(n.p, d, 2),
          s = n.s + 2;
        t.i = this.add(p, t.i, s, time, true);
        t.d = d;
        total += 2;
        if (t.main) {
          if (s > 700) continue;
          if (s < 190 && r() < 2 / 36) {
            const a = (70 * Math.PI) / 180;
            next.push(tip(t.i, unit(plus(plus(v(), d, Math.cos(a)), perp(d), Math.sin(a)))));
          }
          next.push(t);
          continue;
        }
        if (s > t.end || mag(p) > t.F || total > TOTAL * 1.6) continue;
        if (s >= t.next && total < TOTAL) {
          const a = ((30 + r.normal() * 6) * Math.PI) / 180,
            normal = perp(d);
          for (const sign of [1, -1]) next.push(tip(t.i, unit(plus(plus(v(), d, Math.cos(a)), normal, sign * Math.sin(a)))));
          continue;
        }
        next.push(t);
      }
      tips = next;
    }
  }

  /** Nodes revealed since the last call, for the touch test. */
  fresh(): number[] {
    const out: number[] = [];
    while (this.scanned < this.order.length && this.plan[this.order[this.scanned]].t <= this.clock) out.push(this.order[this.scanned++]);
    return out;
  }
  /** After a carry: forget unconfirmed touches and test the revealed arbor again at its new place. */
  rescan() {
    this.scanned = 0;
    for (const [k, p] of this.pairs) if (!p.connected) this.pairs.delete(k);
    this.seen.clear();
  }

  /** Touch test of one revealed node (segment from its parent) against an anchor hash. */
  touch(i: number, dend: Hash, axon: Hash, cells: Neuron[], at: (c: Neuron, node: number, axon: boolean) => Node | undefined, typeOf: (c: Neuron) => number) {
    const n = this.plan[i];
    if (n.parent < 0) return [];
    const a = plus(this.plan[n.parent].p, this.pos),
      b = plus(n.p, this.pos);
    const hash = n.axon ? dend : axon;
    const made: Candidate[] = [];
    const steps = Math.max(1, Math.round(dist(a, b)));
    for (let k = 0; k <= steps; k++) {
      const q = mix(a, b, k / steps),
        key = vkey(q.x, q.y, q.z);
      const hits = hash.get(key);
      if (!hits) continue;
      for (let h = 0; h < hits.length; h += 3) {
        const other = cells[hits[h]],
          tag = hits[h] + ':' + key + ':' + +n.axon;
        if (this.seen.has(tag)) continue;
        this.seen.add(tag);
        const node = at(other, hits[h + 1], !n.axon);
        if (!node) continue;
        const own = this.at[i];
        const c: Candidate = n.axon
          ? { pre: this, post: other, preNode: own, postNode: node, s: hits[h + 2], at: q }
          : { pre: other, post: this, preNode: node, postNode: own, s: n.s, at: q };
        const pt = n.axon ? this.type : typeOf(other),
          qt = n.axon ? typeOf(other) : this.type;
        made.push(...this.prune(c, pt + '-' + qt, (n.axon ? 'o' : 'i') + hits[h]));
      }
    }
    return made;
  }

  private prune(c: Candidate, rule: string, id: string): Candidate[] {
    const R = RULES[rule];
    if (!R) return [];
    const r = this.random;
    let pair = this.pairs.get(id);
    if (!pair) this.pairs.set(id, (pair = { rule: R, u: r(), keep: r() < R[4], m: 0, accepted: [], connected: false }));
    const [kind, f1, soft, mu2] = R;
    const d = c.s;
    const x = kind === 'nac' ? 1.3 * d : d;
    const pd = kind === 'distal' || kind === 'nac' ? 1 - Math.exp(-(((0.4 * x) / 60) ** 2)) : kind === 'proximal' ? Math.exp(-(((0.5 * x) / 60) ** 2)) : 1;
    if (r() > pd || r() > f1) return [];
    pair.m++;
    if (r() > Math.min(1, (2 * soft) / ((1 + Math.exp(-(pair.m - soft) / 5)) * pair.m))) return [];
    pair.accepted.push(c);
    if (pair.connected) return [c];
    if (!pair.keep) return [];
    const S = 1 / (1 + Math.exp((-8 / mu2) * (pair.accepted.length - mu2)));
    if (S < pair.u) return [];
    pair.connected = true;
    return pair.accepted;
  }

  /** Rebuild the drawn arbor up to the growth clock. */
  draw() {
    const buf: Rods = [];
    const T = this.clock,
      P = this.plan;
    const grow = sat((T - 0.05) / 0.6);
    bead(buf, v(), this.radius * (0.35 + 0.65 * grow), this.label, grow, 0, Kind.Body, this.seed % 60);
    let cones = 0;
    for (let i = 0; i < P.length; i++) {
      const n = P[i];
      if (n.parent < 0) continue;
      const a = P[n.parent];
      if (a.t > T) continue;
      const f = n.t <= T ? 1 : sat((T - a.t) / Math.max(1e-3, n.t - a.t));
      const b = f >= 1 ? n.p : mix(a.p, n.p, f);
      rod(buf, a.p, b, a.rad, n.rad, this.label, n.axon ? 0.75 : 1, n.s, n.axon ? Kind.Axon : Kind.Shaft);
      if (f < 1 || (!this.kids[i].length && T - n.t < 0.5)) {
        // growth cone: a small bright lamella at every advancing tip
        if (cones++ < 160) bead(buf, b, n.axon ? 0.5 : 0.85, Label.Protein, 0.9, n.s, n.axon ? Kind.Axon : Kind.Granule);
      }
    }
    for (const sp of this.spines) {
      if (sp.t > T) continue;
      const r = makeRng(sp.seed);
      const a = P[sp.a],
        b = P[sp.b];
      const node = (q: Plan): Node => ({ p: q.p, s: q.s, rad: q.rad, dir: unit(sub(b.p, a.p)) });
      const at = this.rods;
      this.rods = buf;
      spine(this, node(a), node(b), r, 0);
      this.rods = at;
      if (T - sp.t < 0.6) {
        // a new spine swells into place
        const k = sat((T - sp.t) / 0.6);
        for (let j = buf.length - 32; j < buf.length; j += 16) {
          buf[j + 4] = buf[j] + (buf[j + 4] - buf[j]) * k;
          buf[j + 5] = buf[j + 1] + (buf[j + 5] - buf[j + 1]) * k;
          buf[j + 6] = buf[j + 2] + (buf[j + 6] - buf[j + 2]) * k;
        }
      }
    }
    const r = makeRng(this.seed * 5 + 1);
    for (const m of this.marks) {
      const n = P[m.node];
      const size = m.bouton ? r.range(0.32, 0.55) : r.range(0.26, 0.4);
      const off = m.bouton ? n.p : plus(n.p, side(unit(sub(n.p, P[n.parent].p)), r), n.rad + 0.2);
      if (m.t > T) continue;
      bead(buf, off, size * sat((T - m.t) / 0.5 + 0.2), m.bouton ? this.label : Label.Contact, m.bouton ? 0.76 : 0.42, n.s, m.bouton ? Kind.Axon : Kind.Granule);
    }
    if (T > this.end + 3.6) this.done = true;
    return buf;
  }

  /** Population contacts that have appeared within `band` of the focal plane, each reported once. */
  appeared(focus: number, band = 26) {
    const out: { node: Node; bouton: boolean }[] = [];
    this.marks.forEach((m, k) => {
      if (this.emitted.has(k) || m.t > this.clock) return;
      const n = this.at[m.node];
      if (!n || Math.abs(this.pos.z + n.p.z - focus) > band) return;
      this.emitted.add(k);
      out.push({ node: n, bouton: m.bouton });
    });
    return out;
  }

  /** Sections of the planned arbor (dendrite and axon flagged), for attention and contacts. */
  private sectionize() {
    const n = this.plan.length;
    const m = { n, pos: new Float32Array(3 * n), parent: new Int32Array(n), rad: new Float32Array(n), s: new Float32Array(n) };
    this.plan.forEach((q, i) => {
      m.pos.set([q.p.x, q.p.y, q.p.z], 3 * i);
      m.parent[i] = q.parent;
      m.rad[i] = q.rad;
      m.s[i] = q.s;
    });
    const { branches, at } = sections(m, this.plan.map((q) => q.p), false);
    const index = new Map(at.map((node, i) => [node, i]));
    for (const b of branches) b.axon = this.plan[index.get(b.nodes.at(-1)!)!].axon;
    this.branches = branches;
    this.at = at;
  }
}

