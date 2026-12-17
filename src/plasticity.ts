import { Network, type Synapse } from './activity';
import { type Scope, type Entry } from './scope';
import { v, type Node, type V, type Rods, Neuron, Label, Kind, plus, mix, dist, sat, unit, sub, randomDir, rod, bead } from './specimen';
import { makeRng } from './rng';
import { SOMA_NODE } from './data';
import { type Anchor, LABEL_OF, spiny, surface } from './anchor';
import { Seedling, vkey, type Hash, type Candidate } from './seed';

type Segment = { p: V; head: V; size: number };
type Shoot = {
  cell: Neuron;
  base: Node;
  path: Segment[];
  dir: V;
  length: number;
  budget: number;
  rate: number;
  life: number;
  cue: boolean;
  retreat: boolean;
};
/** One synapse between two drawn cells: bouton `pre` on a's axon, contact `post` on b. */
export type Link = {
  a: Neuron;
  b: Neuron;
  pre: Node;
  post: Node;
  /** Varies the close-up's random layout from synapse to synapse. */
  seed: number;
  /** World position of the contact. */
  joint: V;
  recruited?: boolean;
  reach: number;
  syn?: Synapse<Neuron>;
  seeded?: boolean;
};
const somaNode = (c: Neuron): Node => ({ p: v(), s: 0, rad: c.radius, dir: v(1) });

/** Synapses the offline build found between drawn anchors. The bouton is already on the
 * presynaptic axon; the postsynaptic contact is drawn in the presynaptic cell's frame at the
 * bouton's axonal distance, so it lights when the release arrives. */
export function wire(cells: Anchor[], byIndex: Map<number, Anchor>): Link[] {
  const links: Link[] = [];
  for (const a of cells) {
    const r = makeRng(a.seed * 3 + 11);
    for (const o of a.record!.outputs) {
      const b = o.partner === 255 ? undefined : byIndex.get(o.partner);
      const pre = a.axonAt[o.node];
      if (!b || !pre) continue;
      const post = o.mate === SOMA_NODE ? undefined : b.dend[o.mate];
      const joint = plus(a.pos, pre.p);
      const local = sub(joint, b.pos);
      const spot = plus(surface(b, post, r, local), sub(b.pos, a.pos));
      bead(a.rods, spot, r.range(0.32, 0.42), Label.Contact, 1, pre.s + 0.6, Kind.Axon);
      links.push({ a, b, pre, post: post ?? somaNode(b), seed: o.node, joint, reach: 1 });
    }
    // Most of an anchor's synapses are onto cells that are not labelled. A few in-focus ones are
    // kept as links to an unseen partner, so a release can be followed into the cleft.
    const ghosts = a.record!.outputs.filter((o) => o.partner === 255 && a.axonAt[o.node] && Math.abs(a.pos.z + a.axonAt[o.node].p.z) < 26);
    const stride = Math.max(1, Math.floor(ghosts.length / 5));
    for (let g = 0; g < ghosts.length; g += stride) {
      const o = ghosts[g],
        pre = a.axonAt[o.node];
      const joint = plus(a.pos, pre.p);
      const b = new Neuron(plus(joint, randomDir(r), 9), LABEL_OF[o.type] ?? Label.D1, a.seed * 97 + g, 6.5);
      const toward = sub(b.pos, joint);
      bead(a.rods, plus(pre.p, unit(toward), 0.55), r.range(0.3, 0.4), Label.Contact, 0.9, pre.s + 0.6, Kind.Axon);
      links.push({ a, b, pre, post: { p: sub(joint, b.pos), s: 40, rad: 0.6, dir: unit(toward) }, seed: o.node, joint, reach: 1 });
    }
  }
  return links;
}

const TYPE: Record<number, 'SPN' | 'FS' | 'LTS' | 'RS'> = {
  [Label.D1]: 'SPN',
  [Label.D2]: 'SPN',
  [Label.PV]: 'FS',
  [Label.SST]: 'LTS',
  [Label.ChAT]: 'RS',
};
const CODE: Record<number, number> = { [Label.D1]: 0, [Label.D2]: 1, [Label.ChAT]: 2, [Label.PV]: 3, [Label.SST]: 9 };

export class Tissue {
  net = new Network<Neuron>(731);
  links: Link[] = [];
  shoots: Shoot[] = [];
  seeds: Seedling[] = [];
  private entries = new Map<Seedling, Entry>();
  private random = makeRng(703);
  private rest?: V;
  extending = false;
  growing = false;
  private dwell = 0;
  private scan = 0;
  private carried = new Map<Neuron, V>();
  private dendHash: Hash = new Map();
  private axonHash: Hash = new Map();
  private planted = 0;
  constructor(
    public cells: Anchor[],
    private scope: Scope,
    links: Link[],
    private rates: { inPerUm: number; outPerUm: number },
    private cap = 4,
  ) {
    for (const c of cells) {
      this.net.add(c);
      this.net.setType(c, TYPE[c.label]);
      for (const b of c.branches) {
        if (!b.terminal || b.axon || this.random() > 0.16) continue;
        this.sprout(c, b.nodes.at(-1)!, false);
      }
    }
    this.links = links;
    for (const l of links) this.connect(l);
    cells.forEach((c, ci) => {
      const add = (hash: Hash, at: Node[], parent: Int32Array) => {
        for (let i = 0; i < at.length; i++) {
          const p = parent[i];
          if (p < 0 || !at[i] || !at[p]) continue;
          const a = plus(c.pos, at[p].p),
            b = plus(c.pos, at[i].p),
            steps = Math.max(1, Math.round(dist(a, b)));
          let last = -1;
          for (let k = 0; k <= steps; k++) {
            const q = mix(a, b, k / steps),
              key = vkey(q.x, q.y, q.z);
            if (key === last) continue;
            last = key;
            let list = hash.get(key);
            if (!list) hash.set(key, (list = []));
            list.push(ci, i, at[i].s);
          }
        }
      };
      add(this.dendHash, c.dend, c.template.parent);
      add(this.axonHash, c.axonAt, c.record!.axon.parent);
    });
  }
  private connect(l: Link) {
    l.syn = this.net.connect({
      pre: l.a,
      post: l.b,
      preBranch: 0,
      preNode: 0,
      postBranch: 0,
      postNode: 0,
      cableLength: l.pre.s,
      strength: 1,
      evoked: l.seeded,
    });
  }
  /** Density of drawn anchor axons near a point (0..1), for the seedling's attractor cloud. */
  private field(at: V) {
    let n = 0;
    for (let x = -2; x <= 2; x++)
      for (let y = -2; y <= 2; y++)
        for (let z = -2; z <= 2; z++) n += (this.axonHash.get(vkey(at.x + 3 * x, at.y + 3 * y, at.z + 3 * z))?.length ?? 0) / 3;
    return 1 - Math.exp(-n / 14);
  }
  plant(at: V) {
    const type = this.planted++ % 2;
    const s = new Seedling(at, type, 9001 + this.planted * 7919, (p) => this.field(plus(at, p)), this.rates);
    this.seeds.push(s);
    this.entries.set(s, this.scope.load([], s, 'cell'));
    this.net.add(s);
    this.net.setType(s, 'SPN');
    while (this.seeds.length > this.cap) this.remove(this.seeds[0]);
    return s;
  }
  remove(s: Seedling) {
    this.seeds.splice(this.seeds.indexOf(s), 1);
    this.scope.unload(this.entries.get(s)!);
    this.entries.delete(s);
    this.net.remove(s);
    this.links = this.links.filter((l) => l.a !== s && l.b !== s);
    this.shoots = this.shoots.filter((x) => x.cell !== s);
  }
  private sprout(cell: Neuron, base: Node, cue: boolean, aim?: V) {
    const r = this.random;
    this.shoots.push({
      cell,
      base,
      path: [{ p: base.p, head: base.p, size: 0 }],
      dir: aim || base.dir,
      length: 0,
      budget: cue ? r.range(16, 62) : r.range(4, 26),
      rate: cue ? r.range(6, 15) : r.range(0.055, 0.39),
      life: cue ? 8 : r.range(12, 145),
      cue,
      retreat: false,
    });
  }
  moved(c: Neuron, from: V) {
    this.carried.set(c, from);
  }
  fire(c: Neuron) {
    this.net.fire(c);
  }
  age = (c: Neuron) => this.net.time - (this.net.spikes(c).at(-1) ?? -100);
  get all(): Neuron[] {
    return [...this.cells, ...this.seeds];
  }
  private attention(dt: number, pointer?: V) {
    if (!pointer || !this.rest || dist(pointer, this.rest) > 15) {
      this.dwell = 0;
      this.rest = pointer;
      return;
    }
    this.dwell += dt;
    this.scan -= dt;
    if (this.dwell < 0.38 || this.scan > 0) return;
    this.scan = 0.68;
    if (this.shoots.filter((s) => s.cue && !s.retreat).length >= 11) return;
    let best = Infinity,
      winner: Neuron | undefined,
      base: Node | undefined,
      dir: V | undefined;
    for (const c of [...this.cells, ...this.seeds.filter((s) => s.done)]) {
      if (c.moving) continue;
      for (const b of c.branches) {
        if (b.axon) continue;
        for (let i = 1; i < b.nodes.length; i += 3) {
          const n = b.nodes[i];
          if (n.s < 24) continue;
          const p = c.world(n),
            q = this.scope.ray(pointer, p.z),
            d = dist(p, q);
          if (d > 72 || d < 5) continue;
          const score = d + 0.53 * Math.abs(p.z - this.scope.focus) + this.random() * 9;
          if (score >= best || this.shoots.some((s) => s.cell === c && dist(s.base.p, n.p) < 15)) continue;
          best = score;
          winner = c;
          base = n;
          dir = unit(sub(q, p));
        }
      }
    }
    if (winner && base) this.sprout(winner, base, true, dir);
  }
  private grow(dt: number, dose: number, buf: Rods, pointer?: V) {
    this.extending = false;
    this.attention(dt, pointer);
    const rng = this.random;
    for (let index = this.shoots.length - 1; index >= 0; index--) {
      const s = this.shoots[index],
        { cell: c, path, base } = s;
      const off = c.world(base),
        origin = sub(off, base.p);
      const tip = plus(path.at(-1)!.p, origin);
      const target = pointer && this.dwell > 0.36 ? this.scope.ray(pointer, tip.z) : undefined;
      const distance = target ? dist(tip, target) : Infinity;
      const attraction =
        (sat(1 - distance / 72) * sat(this.dwell - 0.35)) / (1 + (tip.z - this.scope.focus) ** 2 / 1500);
      s.life -= dt;
      if (attraction > 0.1) s.life = Math.max(s.life, 7);
      if (s.life < 0) s.retreat = true;
      const speed = s.retreat
        ? -(s.cue ? 3 : 0.46)
        : distance < 2.1
          ? 0
          : (s.rate + attraction * 7) * (1 + dose * 0.63);
      if (s.cue && speed > 0 && s.length < s.budget) this.extending = true;
      s.length = Math.min(s.budget, s.length + dt * speed);
      if (s.length < 0) {
        this.shoots.splice(index, 1);
        if (!s.cue) this.sprout(c, base, false);
        continue;
      }
      while (path.length <= Math.ceil(s.length / 1.35)) {
        const prev = path.at(-1)!.p;
        if (target && attraction > 0)
          s.dir = unit(mix(s.dir, unit(sub(target, plus(origin, prev))), 0.42 * attraction));
        // Filopodia are straight, stiff protrusions: a small wobble, no wandering.
        s.dir = unit(plus(s.dir, randomDir(rng), 0.11));
        const p = plus(prev, s.dir, 1.35);
        path.push({ p, head: plus(p, randomDir(rng), rng.range(0.83, 2.21)), size: rng.range(0.17, 0.42) });
      }
      const label = c.label;
      let a = off;
      for (let j = 1; j < path.length && j - 1 < s.length / 1.35; j++) {
        const f = sat(s.length / 1.35 - j + 1),
          seg = path[j],
          b = mix(a, plus(origin, seg.p), f);
        rod(buf, a, b, 0.3, 0.24, c.label, 0.92, 0);
        const g = sat((s.length - j * 1.35) / 3);
        if (g > 0 && spiny(c.label) && j % 2 === 0) {
          const head = mix(b, plus(origin, seg.head), g);
          rod(buf, b, head, 0.12, 0.12, c.label, 0.73, 0);
          bead(buf, head, seg.size * g, label, 0.88, 0);
        }
        a = b;
      }
      if (s.length > 0.1) bead(buf, a, s.cue ? 0.7 : 0.3, label, 0.95, 0);
    }
  }
  /** Grow seedlings, test their new segments for touches, and wire what survives pruning. */
  private seedlings(dt: number) {
    this.growing = false;
    const cells = this.cells;
    const typeOf = (c: Neuron) => CODE[c.label];
    const at = (c: Neuron, node: number, axon: boolean) => {
      const a = c as Anchor;
      return axon ? a.axonAt[node] : node === SOMA_NODE ? somaNode(c) : a.dend[node];
    };
    for (const s of this.seeds) {
      if (s.locked && s.ghosts < 4) this.ghost(s);
      if (s.done) continue;
      this.growing = true;
      s.clock += dt;
      if (!s.moving) {
        const made: Candidate[] = [];
        for (const i of s.fresh()) made.push(...s.touch(i, this.dendHash, this.axonHash, cells, at, typeOf));
        for (const c of made) {
          const link: Link = {
            a: c.pre,
            b: c.post,
            pre: c.preNode,
            post: c.postNode,
            seed: Math.round(c.preNode.s),
            joint: c.at,
            recruited: true,
            seeded: true,
            reach: 0,
          };
          for (const old of this.links) if (old.syn && old.seeded) old.syn.evoked = false;
          this.links.unshift(link);
          s.locked = true;
          s.movable = false;
        }
      }
      this.scope.update(this.entries.get(s)!, s.draw());
      // A grown cell carries hundreds of population synapses: it is wired, so it stays put.
      if (s.done) {
        s.locked = true;
        s.movable = false;
      }
    }
  }
  /** Turn a few of a wired seedling's in-focus population contacts into links to an unseen partner,
   *  so its newest synapses can be inspected in the cleft like the anchors' contacts. */
  private ghost(s: Seedling) {
    const r = this.random;
    for (const c of s.appeared(this.scope.focus)) {
      if (s.ghosts >= 4 || r() > 0.4) continue;
      s.ghosts++;
      const joint = plus(s.pos, c.node.p),
        other = new Neuron(plus(joint, randomDir(r), 9), r() < 0.5 ? Label.D1 : Label.D2, s.seed * 131 + s.ghosts, 6.5),
        toward = unit(sub(other.pos, joint)),
        far: Node = { p: sub(joint, other.pos), s: 60, rad: c.bouton ? 0.6 : 0.25, dir: toward };
      this.links.push(
        c.bouton
          ? { a: s, b: other, pre: c.node, post: far, seed: Math.round(c.node.s), joint, recruited: true, seeded: true, reach: 0 }
          : { a: other, b: s, pre: far, post: c.node, seed: 0, joint, recruited: true, seeded: true, reach: 0 },
      );
    }
  }
  step(dt: number, dose: number, pointer?: V, hover?: Neuron) {
    const buf: Rods = [];
    for (const c of this.seeds) c.carry(dt);
    for (const [cell, start] of this.carried)
      if (!cell.moving) {
        if (cell instanceof Seedling && dist(cell.pos, start) > 1) cell.rescan();
        this.carried.delete(cell);
      }
    this.seedlings(dt);
    this.grow(dt, dose, buf, pointer);
    const now = this.net.time;
    for (const l of this.links) {
      if (!l.seeded) continue;
      // A new contact gathers over ~0.8 s, then transmits. Release lights both sides.
      l.reach = Math.min(1, l.reach + dt * 1.25);
      if (l.reach === 1 && !l.syn) this.connect(l);
      const since = l.syn ? now - this.net.lastRelease(l.syn) : Infinity;
      const glow = since < 0 ? 0 : Math.exp(-since * 2.4);
      const k = l.reach * (1 + 1.4 * glow) * (hover === l.a || hover === l.b ? 1.2 : 1);
      const bouton = plus(l.a.pos, l.pre.p),
        contact = mix(bouton, plus(l.b.pos, l.post.p), Math.min(0.5, (l.post.rad + 0.3) / (dist(bouton, plus(l.b.pos, l.post.p)) || 1)));
      bead(buf, bouton, 0.62 * l.reach, l.a.label, 0.9 * k, 0, Kind.Axon);
      bead(buf, contact, 0.4 * l.reach, Label.Contact, 0.95 * k, 0, Kind.Axon);
    }
    this.net.step(dt);
    return buf;
  }
}
