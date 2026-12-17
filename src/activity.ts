/**
 * Electrical activity: the cells as a small spiking network. A double-clicked soma fires, and the
 * spike runs on through the synapses the tissue has made.
 *
 * - A Network holds the cells and the synapses between them. The host adds every cell, calls
 *   `step(dt)` once per frame and `fire(cell)` when a soma is double-clicked or double-tapped.
 *   plasticity.ts decides where synapses are and calls `connect`; the Network decides what they do.
 * - Time: `time` is wall-clock seconds since the network started (the host's dt summed). Spike
 *   times from `spikes()` and `lastRelease()` are on that clock. Any slowing of electrical events
 *   for watchability is internal to this file.
 * - `arrival(cell, s, axon)` is the wall-clock delay after a somatic spike at which the signal
 *   reaches path distance `s` µm from the soma, down the axon or back into the dendrites. A
 *   synapse's delay is the axon arrival at its bouton, so the travelling front the renderer draws
 *   and the moment the target responds agree.
 * - Nothing allocates per frame in proportion to the number of nodes, and a network nobody fires
 *   costs close to nothing (`step` returns at once when every cell is asleep at rest).
 * - Seeded and deterministic for a given sequence of host calls (no Math.random()).
 *
 * THE MODEL
 *
 * Each cell is one Izhikevich (2003) point neuron, v' = 0.04v² + 5v + 140 - u + I, u' = a(bv - u),
 * spike at v >= 30 mV, then v <- c, u <- u + d. Parameter sets are Fig. 2 of the paper: RS
 * (0.02, 0.2, -65, 8) is the default; its large d is the spike-frequency adaptation that helps a
 * cascade end. Integration is the paper's own scheme at half its step: two 0.25 ms half-steps of v,
 * then one 0.5 ms step of u. A 2 ms absolute refractory period holds v at reset.
 *
 * Synapses are conductance based, I = g (E - v), with g jumping on transmitter release and
 * decaying exponentially. Excitatory: E = 0 mV, tau = 3 ms (the active-resource decay tau_in of
 * the depressing synapse in Tsodyks, Pawelzik & Markram 1998, Fig. 1A). Cells of an inhibitory
 * type make inhibitory synapses: E = -75 mV, tau = 6 ms (typical GABA_A values). Every contact
 * has Tsodyks-Markram short-term depression with the same paper's interpyramidal set,
 * U_SE = 0.5, tau_rec = 800 ms: a release uses half the available resources, which then recover
 * over about a second. A contact's conductance is scaled by its `strength` (its maturity).
 *
 * THE STYLISATIONS (said plainly, so a neuroscientist can see exactly where the picture departs)
 *
 * 1. Slow motion. While anything electrical is in flight (a spike in an axon, a synaptic current,
 *    a depolarised cell) the model runs SLOW_MOTION = 30 times slower than the wall clock, so a
 *    1 ms spike lasts two frames and a cascade unfolds over one to three seconds. When everything
 *    is quiet the model clock runs at real time, so recovery between cascades (depression,
 *    adaptation) takes the second or so it really takes. It is a high-speed camera that starts on
 *    the event: every electrical time constant keeps its published value relative to the others.
 *    The calcium indicator is not slowed: the renderer reads spike times on the wall clock.
 * 2. Conduction is slowed a further FRONT_DILATION / SLOW_MOTION ≈ 17 times, so the front is seen
 *    to travel: 0.5 m/s (a typical unmyelinated axon, and the back-propagation speed reported by
 *    Stuart, Schiller & Sakmann 1997) becomes 1 mm/s on screen, 300 µm of axon in 0.3 s. Strict
 *    30x slow motion would cross it in one frame. Because the synaptic delay is this arrival
 *    time, a hop takes ~10 ms of model time instead of the real ~1 ms: spike order and the
 *    relative delays between contacts are kept, absolute latency is not.
 * 3. A single mature contact is strong enough to fire a resting target on its own: peak
 *    conductance SYN_PEAK = 0.3, 2.3 times the 0.131 that just fires a resting RS cell (computed
 *    with this integrator), first spike ~3 ms of model time (~0.1 s on screen) after it arrives.
 *    A real unitary EPSP is ~1 mV; one drawn contact stands for the bundle of synapses that
 *    "these two cells are wired" means. Depression and adaptation then do the limiting: a
 *    contact used once (x = 0.5) still fires a rested target, used twice in quick succession
 *    (x = 0.25) it does not; a target that has just fired needs 0.345 (u raised by d), more than
 *    one fresh contact gives. Coincident inputs sum. Strength scales each contact's conductance,
 *    so one contact alone fires its target from strength ~0.45 (FULL_TARGET).
 * 4. Branching control. Which targets a spike reaches is probabilistic (real boutons release with
 *    probability 0.1-0.9) and normalised by out-degree: target cell j is reached with
 *    p_j = min(1, BRANCHING w_j / max(1, W)), w_j its summed contact strength over FULL_TARGET
 *    capped at 1 and W the sum of w_j. The draw is systematic (one seeded uniform number laid
 *    across the targets), so the number reached is always floor or ceil of the sum of p_j: a
 *    spike reaches about BRANCHING target cells however the cells are wired, a cell with one
 *    target always reaches it, and a hub never misses all of its targets by chance. Inhibitory
 *    cells reach all their targets. Depression, adaptation and the refractory period then thin
 *    the cascade. Recruited inhibition is stood in for by a brake and a hard cap: past
 *    CASCADE_KNEE spikes in one cascade the release probability falls linearly to zero at
 *    CASCADE_CAP, and at the cap every active cell receives a strong inhibitory conductance
 *    (CAP_SHUNT), so even a type that bursts on its own stops. A cascade is everything between a
 *    quiet network and the next quiet network.
 */
import { makeRng, type Rng } from "./rng";

/** Minimum path information for propagation, independent of the embedding dimension. */
interface Cable { branches: readonly {s0:number}[]; p: {step:number} }

export interface Synapse<T> {
  pre: T;
  post: T;
  /** Current measured length for deformable three-dimensional routes. */
  cableLength?: number;
  /** Prefer the aggregate release of a mature bundle on direct stimulation. */
  evoked?: boolean;
  /** Bouton on the pre cell's axon: branch id and node index. */
  preBranch: number;
  preNode: number;
  /** Contact on the post cell's dendrite: branch id and node index. */
  postBranch: number;
  postNode: number;
  /** 0..1: how established the contact is. The host raises it as a contact matures; the Network scales its effect by it. */
  strength: number;
  /** Network.time when it was made. */
  born: number;
}

/** Izhikevich (2003) parameters: a (1/ms), b, c (mV), d, and whether the cell's synapses inhibit. */
interface NeuronType {
  a: number;
  b: number;
  c: number;
  d: number;
  inhibitory: boolean;
}

/** Fig. 2 of Izhikevich 2003, plus SPN. RS is the default. */
const neuronTypes = {
  /** Regular spiking: the typical cortical pyramidal cell, strongly adapting. */
  RS: { a: 0.02, b: 0.2, c: -65, d: 8, inhibitory: false },
  /** Fast spiking (PV-like interneuron). */
  FS: { a: 0.1, b: 0.2, c: -65, d: 2, inhibitory: true },
  /** Low-threshold spiking (SST-like interneuron). */
  LTS: { a: 0.02, b: 0.25, c: -65, d: 2, inhibitory: true },
  /** Striatal spiny projection neuron: regular-spiking dynamics, GABAergic output. */
  SPN: { a: 0.02, b: 0.2, c: -65, d: 8, inhibitory: true },
} satisfies Record<string, NeuronType>;
type NeuronTypeName = keyof typeof neuronTypes;

// ---- Parameters (model time in ms, mV; see the header for what is published and what is chosen) ----

/** Model ms per wall ms while anything electrical is in flight (between cascades the model runs at real time). */
const SLOW_MOTION = 30;
/** Integration step (model ms). */
const STEP_MS = 0.5;
/** Spike peak (mV), Izhikevich 2003. */
const V_PEAK = 30;
/** Absolute refractory period (model ms). */
const REFRACTORY_MS = 2;
/** Reversal potentials (mV). */
const E_EXC = 0;
const E_INH = -75;
/** Synaptic conductance decay (model ms): Tsodyks 1998 tau_in for excitation; a typical GABA_A value for inhibition. */
const TAU_EXC_MS = 3;
const TAU_INH_MS = 6;
/** Tsodyks-Markram depressing synapse (Tsodyks, Pawelzik & Markram 1998, Fig. 1A): fraction used per release, recovery (model ms). */
const TM_USE = 0.5;
const TM_RECOVERY_MS = 800;
/** Peak conductance of one fresh, mature excitatory contact (dimensionless, Izhikevich current per mV): 2.3 x the 0.131 that just fires a resting RS cell, so a contact used once (x = 0.5) still fires a rested target and one used twice does not. */
const SYN_PEAK = 0.3;
/** Peak conductance of one fresh inhibitory contact (chosen; enough to veto a single excitatory input). */
const SYN_PEAK_INH = 0.3;
/** Expected number of target cells one spike releases onto (out-degree normalisation of release probability). */
const BRANCHING = 1.25;
/** Summed contact strength at which a target counts as a whole target in that normalisation (about where one contact alone fires a resting cell, 0.131 / SYN_PEAK). */
const FULL_TARGET = 0.45;
/** Spikes in one cascade after which recruited inhibition starts to brake release, and the hard cap at which it stops it. */
const CASCADE_KNEE = 24;
const CASCADE_CAP = 48;
/** Inhibitory conductance a cell receives for each spike it fires past the cap (chosen: silences a chattering cell within a spike or two). */
const CAP_SHUNT = 1;
/** Inter-spike interval (model ms) of a burst asked for with fire(cell, n). */
const BURST_ISI_MS = 8;
/** Conduction velocity (m/s) of the axon and of the spike back-propagating into the dendrites (see the header). */
const AXON_VELOCITY = 0.5;
const BAP_VELOCITY = 0.5;
/** How much slower than real the travelling fronts are shown (wall s per real s): about 1 mm/s on screen. */
const FRONT_DILATION = 500;
/** A cell this far above rest (mV), or with this much synaptic conductance, keeps the model in slow motion. */
const V_ACTIVE = 2;
const G_ACTIVE = 0.01;
/** A cell this close to rest in v and u (and with no conductance) is put to sleep and costs nothing. */
const V_SLEEP = 1e-3;
const G_SLEEP = 1e-5;
/** Most integration steps in one frame (a long hitch is absorbed rather than replayed). */
const MAX_STEPS_SLOW = 256;
const MAX_STEPS_FAST = 48;
/** Spike times older than this (wall s) are dropped. */
const SPIKE_MEMORY = 20;

const DECAY_EXC = Math.exp(-STEP_MS / TAU_EXC_MS);
const DECAY_INH = Math.exp(-STEP_MS / TAU_INH_MS);
const HALF = STEP_MS / 2;
/** On-screen front speeds (µm per wall second). */
const AXON_SPEED = (AXON_VELOCITY * 1e6) / FRONT_DILATION;
const BAP_SPEED = (BAP_VELOCITY * 1e6) / FRONT_DILATION;

/** Per-cell state. */
class Neuron<T> {
  type: NeuronType;
  v = 0;
  u = 0;
  vRest = 0;
  uRest = 0;
  gE = 0;
  gI = 0;
  awake = false;
  /** Model ms until which the cell is refractory. */
  refractory = -Infinity;
  /** Somatic spike times, wall s. */
  readonly spikes: number[] = [];
  // Scratch for propagate(): which spike last touched this cell as a target, its summed contact strength, and the release draw.
  mark = 0;
  pair = 0;
  counted = false;
  decided = false;
  release = false;

  constructor(readonly cell: T, type: NeuronType) {
    this.type = type;
    this.setType(type);
  }

  setType(type: NeuronType): void {
    this.type = type;
    // Resting state: the lower root of 0.04v² + (5 - b)v + 140 = 0.
    const q = 5 - type.b;
    this.vRest = (-q - Math.sqrt(Math.max(0, q * q - 22.4))) / 0.08;
    this.uRest = type.b * this.vRest;
    this.v = this.vRest;
    this.u = this.uRest;
  }
}

/** A synapse with its depression state. */
interface Contact<T> extends Synapse<T> {
  /** Available resources (Tsodyks-Markram x), as of `used`. */
  x: number;
  /** Model ms of the last release. */
  used: number;
  /** Wall s at which its last release reached the target, or -Infinity. */
  released: number;
}

/** Something due at a model time: a synaptic conductance arriving at a target, or a forced spike. */
interface Pending<T> {
  t: number;
  target: Neuron<T>;
  g: number;
  inhibitory: boolean;
  force: boolean;
  from: Contact<T> | null;
}

export class Network<T extends Cable> {
  readonly cells: T[] = [];
  readonly synapses: Synapse<T>[] = [];
  /** Wall-clock seconds since the network started. */
  time = 0;
  /** Model time (ms): runs SLOW_MOTION times slower than `time` during a cascade, at real time otherwise. */
  model = 0;
  /** True while anything electrical is in flight (the model is in slow motion). */
  busy = false;
  /** Spikes in the current (or last) cascade. */
  private cascade = 0;

  private readonly rng: Rng;
  private readonly neurons = new Map<T, Neuron<T>>();
  private readonly awake: Neuron<T>[] = [];
  /** Binary min-heap on t, and a pool of spent entries. */
  private readonly heap: Pending<T>[] = [];
  private readonly pool: Pending<T>[] = [];
  /** Model ms not yet integrated (less than one step). */
  private carry = 0;
  private stamp = 0;

  constructor(seed = 1) {
    this.rng = makeRng(seed ^ 0x5bd1e995);
  }

  add(cell: T): void {
    if (!this.cells.includes(cell)) this.cells.push(cell);
    this.neuron(cell);
  }

  remove(cell: T): void {
    const i = this.cells.indexOf(cell);
    if (i >= 0) this.cells.splice(i, 1);
    for (let k = this.synapses.length - 1; k >= 0; k--) {
      const s = this.synapses[k];
      if (s.pre === cell || s.post === cell) this.synapses.splice(k, 1);
    }
    const n = this.neurons.get(cell);
    if (!n) return;
    this.neurons.delete(cell);
    const a = this.awake.indexOf(n);
    if (a >= 0) this.awake.splice(a, 1);
    // Drop whatever was on its way to it.
    const kept = this.heap.filter((p) => p.target !== n);
    if (kept.length !== this.heap.length) {
      this.heap.length = 0;
      for (const p of kept) this.push(p);
    }
  }

  connect(s: Omit<Synapse<T>, "born">): Synapse<T> {
    const syn: Contact<T> = { ...s, born: this.time, x: 1, used: -Infinity, released: -Infinity };
    this.neuron(syn.pre);
    this.neuron(syn.post);
    this.synapses.push(syn);
    return syn;
  }

  /** Give a cell another Izhikevich type (RS by default). It is reset to that type's rest. */
  setType(cell: T, name: NeuronTypeName): void {
    const n = this.neuron(cell);
    n.setType(neuronTypes[name]);
    n.gE = n.gI = 0;
  }

  /**
   * The cell's soma was double-clicked: it fires now (a forced spike, as from a brief
   * strong current injection; if it fired within the refractory period, as soon as that ends).
   * `spikes` > 1 asks for a short burst at BURST_ISI_MS.
   */
  fire(cell: T, spikes = 1): void {
    const n = this.neuron(cell);
    this.begin();
    for (let k = 0; k < spikes; k++) {
      const t = Math.max(this.model + k * BURST_ISI_MS, n.refractory);
      if (k === 0 && t <= this.model) this.spike(n, this.model, this.time);
      else this.schedule(t, n, 0, false, true, null);
    }
  }

  step(dt: number): void {
    const t0 = this.time;
    this.time += dt;
    if (!this.awake.length && !this.heap.length) {
      this.carry = 0;
      if (this.busy) this.end();
      return;
    }
    // Slow motion while anything is in flight, real time otherwise (see the header).
    const rate = this.busy || this.heap.length ? 1 / SLOW_MOTION : 1;
    if (rate < 1 && !this.busy) this.begin();
    this.carry += dt * 1000 * rate;
    let steps = Math.floor(this.carry / STEP_MS);
    this.carry -= steps * STEP_MS;
    steps = Math.min(steps, rate < 1 ? MAX_STEPS_SLOW : MAX_STEPS_FAST);
    const m0 = this.model;
    let active = false;
    for (let k = 0; k < steps; k++) {
      const m = this.model;
      // Deliver what is due within this step (to the nearest step).
      while (this.heap.length && this.heap[0].t <= m + HALF) {
        const p = this.pop();
        const wall = Math.min(this.time, t0 + (m - m0) / (1000 * rate));
        if (p.force) {
          if (m >= p.target.refractory) this.spike(p.target, m, wall);
          else this.schedule(p.target.refractory, p.target, 0, false, true, null);
        } else {
          if (p.inhibitory) p.target.gI += p.g;
          else p.target.gE += p.g;
          if (p.from) p.from.released = wall;
          this.wake(p.target);
        }
        this.pool.push(p);
      }
      const mEnd = m + STEP_MS;
      this.model = mEnd;
      const wallEnd = Math.min(this.time, t0 + (mEnd - m0) / (1000 * rate));
      active = false;
      for (let i = this.awake.length - 1; i >= 0; i--) {
        const n = this.awake[i];
        const T = n.type;
        if (m < n.refractory) n.v = T.c;
        else {
          const I = n.gE * (E_EXC - n.v) + n.gI * (E_INH - n.v);
          let v = n.v;
          v += HALF * (0.04 * v * v + 5 * v + 140 - n.u + I);
          if (v < V_PEAK) v += HALF * (0.04 * v * v + 5 * v + 140 - n.u + I);
          n.v = v;
        }
        n.gE *= DECAY_EXC;
        n.gI *= DECAY_INH;
        if (n.v >= V_PEAK) {
          this.spike(n, mEnd, wallEnd);
          active = true;
          continue;
        }
        n.u += STEP_MS * T.a * (T.b * n.v - n.u);
        if (n.v > n.vRest + V_ACTIVE || n.gE > G_ACTIVE || n.gI > G_ACTIVE || mEnd < n.refractory) active = true;
        else if (Math.abs(n.v - n.vRest) < V_SLEEP && Math.abs(n.u - n.uRest) < V_SLEEP && n.gE + n.gI < G_SLEEP) {
          // At rest: snap to it exactly and stop integrating (swap-remove; the moved entry was already stepped).
          n.v = n.vRest;
          n.u = n.uRest;
          n.gE = n.gI = 0;
          n.awake = false;
          this.awake[i] = this.awake[this.awake.length - 1];
          this.awake.pop();
        }
      }
    }
    if (steps === 0) active = this.busy;
    if (this.busy && !active && !this.heap.length) this.end();
    else if (!this.busy && (active || this.heap.length)) this.begin();
  }

  /** Somatic spike times (wall clock), oldest first, at least the last 10 s. */
  spikes(cell: T): readonly number[] {
    const n = this.neurons.get(cell);
    if (!n || !n.spikes.length) return EMPTY;
    const list = n.spikes;
    while (list.length && list[0] < this.time - SPIKE_MEMORY) list.shift();
    return list;
  }

  /** Wall-clock seconds after a somatic spike at which the signal reaches path distance s (µm) along the axon or back into the dendrites. */
  arrival(_cell: T, s: number, axon: boolean): number {
    return Math.max(0, s) / (axon ? AXON_SPEED : BAP_SPEED);
  }

  /** Wall-clock time at which this contact last released transmitter onto its target (-Infinity if never). */
  lastRelease(syn: Synapse<T>): number {
    return (syn as Contact<T>).released ?? -Infinity;
  }

  // ---- internals ----

  private neuron(cell: T): Neuron<T> {
    let n = this.neurons.get(cell);
    if (!n) {
      n = new Neuron<T>(cell, neuronTypes.RS);
      this.neurons.set(cell, n);
    }
    return n;
  }

  private wake(n: Neuron<T>): void {
    if (n.awake) return;
    n.awake = true;
    this.awake.push(n);
  }

  /** A cascade starts when a quiet network is disturbed. */
  private begin(): void {
    if (this.busy) return;
    this.busy = true;
    // A remainder left over at real-time rate would be 30 times too long in slow motion.
    this.carry = 0;
    this.cascade = 0;
  }

  private end(): void {
    this.busy = false;
  }

  private spike(n: Neuron<T>, m: number, wall: number): void {
    const T = n.type;
    n.v = T.c;
    n.u += T.d;
    n.refractory = m + REFRACTORY_MS;
    n.spikes.push(wall);
    while (n.spikes[0] < wall - SPIKE_MEMORY) n.spikes.shift();
    this.wake(n);
    this.begin();
    this.cascade++;
    // At the cap, recruited inhibition lands on every active cell (a bursting type would otherwise go on firing on its own).
    if (this.cascade >= CASCADE_CAP) for (const a of this.awake) a.gI += CAP_SHUNT;
    this.propagate(n, m);
  }

  /** Release onto the cell's targets: out-degree normalised (systematic draw), braked late in a cascade, depressed per contact. */
  private propagate(n: Neuron<T>, m: number): void {
    const cell = n.cell;
    const syns = this.synapses as Contact<T>[];
    const stamp = ++this.stamp;
    // Sum each target's contact strength, then count targets (a weak contact counts in proportion).
    for (let i = 0; i < syns.length; i++) {
      const s = syns[i];
      if (s.pre !== cell || !(s.strength > 0)) continue;
      const t = this.neuron(s.post);
      if (t.mark !== stamp) {
        t.mark = stamp;
        t.pair = 0;
        t.counted = false;
        t.decided = false;
      }
      t.pair += s.strength;
    }
    let targets = 0;
    for (let i = 0; i < syns.length; i++) {
      const s = syns[i];
      if (s.pre !== cell || !(s.strength > 0)) continue;
      const t = this.neuron(s.post);
      if (t.counted) continue;
      t.counted = true;
      // From here on `pair` is the target's weight in the normalisation.
      t.pair = Math.min(1, t.pair / FULL_TARGET);
      targets += t.pair;
    }
    if (targets === 0) return;
    const spikes = this.cascade;
    const brake = Math.min(1, Math.max(0, (CASCADE_CAP - spikes) / (CASCADE_CAP - CASCADE_KNEE)));
    if (brake <= 0) return;
    const inhibitory = n.type.inhibitory;
    // Target j is reached with p_j = min(1, BRANCHING w_j / max(1, W)) x brake (w_j its summed
    // contact strength over FULL_TARGET, capped at 1; W their sum), drawn systematically: one
    // uniform offset laid across the targets in order, so the number reached is floor or ceil of
    // the sum of p_j and a cell with targets never misses them all by chance.
    const scale = (inhibitory ? 1 : BRANCHING / Math.max(1, targets)) * brake;
    const offset = this.rng();
    let acc = 0;
    // A directly stimulated bundle has many co-located release sites. Spend
    // the first unit of the branching budget on that target. Keep depression,
    // conductance, the stochastic remainder and the safety brake intact.
    const relay = spikes === 1 ? syns.find(s => s.pre === cell && s.evoked && s.strength > 0)?.post : undefined;
    const pre = cell.branches;
    const um = cell.p.step;
    for (let i = 0; i < syns.length; i++) {
      const s = syns[i];
      if (s.pre !== cell || !(s.strength > 0)) continue;
      const t = this.neuron(s.post);
      if (!t.decided) {
        t.decided = true;
        const p = !relay ? Math.min(1, scale * t.pair) :
          s.post === relay ? brake : Math.min(1, (BRANCHING - 1) * brake * t.pair / Math.max(1, targets - 1));
        const lo = acc;
        acc += p;
        t.release = p >= 1 || Math.ceil(acc - offset) > Math.ceil(lo - offset);
      }
      if (!t.release) continue;
      const b = pre[s.preBranch];
      if (!b) continue;
      // Tsodyks-Markram: resources recover toward 1 since the last release, then U of them are used.
      s.x = 1 - (1 - s.x) * Math.exp(-(m - s.used) / TM_RECOVERY_MS);
      const used = TM_USE * s.x;
      s.x -= used;
      s.used = m;
      // Each contact acts on its own, scaled by its maturity; several contacts onto one cell sum where their arrivals overlap.
      const g = (inhibitory ? SYN_PEAK_INH : SYN_PEAK) * Math.min(1, s.strength) * (used / TM_USE);
      const delay = (this.arrival(cell, s.cableLength ?? (b.s0 + s.preNode * um), true) * 1000) / SLOW_MOTION;
      this.schedule(m + delay, t, g, inhibitory, false, s);
    }
  }

  private schedule(t: number, target: Neuron<T>, g: number, inhibitory: boolean, force: boolean, from: Contact<T> | null): void {
    const p = this.pool.pop() ?? { t: 0, target, g: 0, inhibitory: false, force: false, from: null };
    p.t = t;
    p.target = target;
    p.g = g;
    p.inhibitory = inhibitory;
    p.force = force;
    p.from = from;
    this.push(p);
  }

  private push(p: Pending<T>): void {
    const h = this.heap;
    let i = h.length;
    h.push(p);
    while (i > 0) {
      const up = (i - 1) >> 1;
      if (h[up].t <= p.t) break;
      h[i] = h[up];
      i = up;
    }
    h[i] = p;
  }

  private pop(): Pending<T> {
    const h = this.heap;
    const top = h[0];
    const last = h.pop()!;
    if (h.length) {
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        if (l >= h.length) break;
        const r = l + 1;
        const c = r < h.length && h[r].t < h[l].t ? r : l;
        if (h[c].t >= last.t) break;
        h[i] = h[c];
        i = c;
      }
      h[i] = last;
    }
    return top;
  }
}

const EMPTY: readonly number[] = [];
