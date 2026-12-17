/** Seeded random numbers, so every cell is reproducible from its seed. */
export interface Rng {
  /** Uniform in [0, 1). */
  (): number;
  /** Uniform in [a, b). */
  range(a: number, b: number): number;
  /** Standard normal. */
  normal(): number;
  /** exp(normal): median `median`, spread `sigma` in log units. */
  lognormal(median: number, sigma: number): number;
  /** True with probability p. */
  chance(p: number): boolean;
  /** Poisson count with the given mean (small means only). */
  poisson(mean: number): number;
}

export function makeRng(seed: number): Rng {
  let a = (seed >>> 0) || 0x9e3779b9;
  // mulberry32
  const next = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const rng = next as Rng;
  rng.range = (lo, hi) => lo + (hi - lo) * next();
  rng.normal = () => {
    const u = Math.max(next(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(6.283185307179586 * next());
  };
  rng.lognormal = (median, sigma) => median * Math.exp(sigma * rng.normal());
  rng.chance = (p) => next() < p;
  rng.poisson = (mean) => {
    const limit = Math.exp(-mean);
    let k = 0;
    let p = next();
    while (p > limit && k < 64) {
      k++;
      p *= next();
    }
    return k;
  };
  return rng;
}
