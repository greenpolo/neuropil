/** Deterministic value noise: the same inputs give the same texture every frame. */

/** Hash two integers to [0, 1). */
function hash01(a: number, b: number): number {
  let x = Math.imul(a | 0, 0x9e3779b1) ^ Math.imul((b | 0) + 0x632be5ab, 0x85ebca6b);
  x ^= x >>> 15;
  x = Math.imul(x, 0x2c1b3c6d);
  x ^= x >>> 12;
  x = Math.imul(x, 0x297a2d39);
  x ^= x >>> 15;
  return (x >>> 0) / 4294967296;
}

/** Smooth 2D noise in [-1, 1]. */
export function noise2(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const h = (i: number, j: number) => hash01(i * 7919 + j, seed);
  const a = h(ix, iy) * (1 - ux) + h(ix + 1, iy) * ux;
  const b = h(ix, iy + 1) * (1 - ux) + h(ix + 1, iy + 1) * ux;
  return (a * (1 - uy) + b * uy) * 2 - 1;
}
