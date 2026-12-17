/** Second objective. A longitudinal optical section at one marked junction.
 * 1 unit = 10 nm. Two curved membrane sheets; a section through a cloud of
 * labelled organelles, not a screen overlay. The contact seed fixes the
 * internal anatomy. Time in this field is deliberately stretched. */
import { makeRng } from './rng';
import { noise2 } from './noise';
import { type V, type Rods, Label, Kind, v, rod, bead, dist, plus, mix, sat, randomDir } from './specimen';
import type { Link } from './plasticity';
const { sin, cos, abs } = Math;
const ramp = (x: number) => sat(x) ** 2 * (3 - 2 * sat(x));
const active = [-9, 1.1, 9.8];
// The folds on either side are correlated at the active zone, parting
// toward the flanks. A vesicle surface merges into the upper membrane.
function surface(x: number, z: number, side: number) {
  const r = x * x + 0.78 * z * z;
  return (
    -0.14 * x +
    0.57 * sin(0.21 * x + 0.09 * z) +
    0.42 * sin(0.24 * z + 0.4) +
    side * (1.48 + 0.0038 * r + 0.021 * Math.max(0, Math.sqrt(r) - 14) ** 2)
  );
}
export class Cleft {
  static: Rods = [];
  private rng;
  private packets: { p: V; to: V; start: number; speed: number; seed: number }[][] = [];
  private pre;
  private post;
  constructor(public link: Link) {
    const r = (this.rng = makeRng(link.a.seed * 311 + link.b.seed * 7 + link.seed));
    this.pre = link.a.label;
    this.post = link.b.label;
    const buf = this.static;
    for (const side of [-1, 1]) {
      const label = side === -1 ? this.pre : this.post;
      for (let i = 0; i < 11200; i++) {
        const x = r.range(-43, 43),
          z = r.range(-19, 19),
          y = surface(x, z, side);
        if (side === -1 && abs(z) < 2.4 && active.some((a) => abs(a - x) < 2.2)) continue;
        const offset = r.normal() * 0.158;
        const p = v(x, y + offset, z);
        const bright = 0.41 + 0.43 * noise2(x * 0.35, z * 0.3, label + 3) + 0.3 * r();
        bead(buf, p, r.range(0.12, 0.32), label, bright, 0);
        if (i % 3 === 0)
          rod(
            buf,
            p,
            plus(p, v(r.normal() * 0.11, 0.47 * side, r.normal() * 0.11)),
            0.1,
            0.085,
            label,
            0.39,
            0,
          );
        if (i % 14 === 0) bead(buf, p, r.range(0.16, 0.4), Label.Protein, 0.74, 0);
        if (side === 1 && x * x + z * z < 256 && i % 3 === 0) {
          const pp = v(x, y + r.range(0.65, 2.33), z);
          bead(buf, pp, r.range(0.13, 0.38), r.chance(0.74) ? label : Label.PSD, r.range(0.37, 0.98), 0);
        }
      }
      // Heterogeneous cytosol; short filament bundles curling into the spine.
      for (let i = 0; i < 7100; i++) {
        const x = r.range(-55, 55),
          z = r.range(-22, 22),
          y = surface(x, z, side) + side * r.range(0.5, 50);
        const n = noise2(x * 0.21, y * 0.13, label);
        bead(buf, v(x, y, z), r.range(0.12, 0.72), label, Math.max(0.05, r.range(0.09, 0.26) + n * 0.14), 0);
      }
      for (let k = 0; k < (side === 1 ? 85 : 36); k++) {
        let x = r.range(-36, 36),
          z = r.range(-15, 15),
          p = v(x, surface(x, z, side) + side * r.range(1, 9), z);
        let slope = r.range(-0.31, 0.31);
        for (let j = 0; j < 80; j++) {
          slope = 0.91 * slope + r.normal() * 0.113;
          const q = plus(p, v(slope - 0.12, 0.49 * side, r.normal() * 0.3));
          rod(buf, p, q, 0.074, 0.08, label, r.range(0.21, 0.47), 0);
          p = q;
          if (r.chance(0.18)) bead(buf, p, 0.16, Label.Protein, 0.44, 0);
        }
      }
    }
    // The reserve pool. Keep a half-space clear above each docking site.
    const centres: V[] = [];
    for (let i = 0; i < 700; i++) {
      const x = r.range(-36, 36),
        z = r.range(-12, 12),
        p = v(x, surface(x, z, -1) - r.range(2.6, 27), z);
      if (
        active.some((a) => dist(p, v(a, surface(a, 0, -1) - 4, 0)) < 5) ||
        centres.some((q) => dist(p, q) < 4.65)
      )
        continue;
      centres.push(p);
      this.vesicle(buf, p, r.range(1.68, 2.45), r.range(0.5, 0.99));
    }
    for (let i = 0; i < 65; i++) {
      const x = r.range(-15, 15),
        z = r.range(-5, 5),
        y = surface(x, z, 1);
      const p = v(x, y, z);
      for (const sign of [-1, 1]) {
        const a = plus(p, v(0.12 * sign, 0.42)),
          b = plus(p, v(0.25 * sign, -0.58));
        rod(buf, a, b, 0.11, 0.16, Label.Protein, r.range(0.57, 0.98), 0);
        bead(buf, b, 0.19, Label.PSD, 0.87, 0);
      }
    }
    for (const x of active) {
      const packet = [];
      for (let i = 0; i < 71; i++) {
        const p = plus(v(x, surface(x, 0, -1), 0), randomDir(r), 0.21 * r());
        const tx = x + r.normal() * 3,
          tz = r.normal() * 1.72;
        packet.push({
          p,
          to: v(tx, surface(tx, tz, 1) - 0.42, tz),
          start: r.range(0, 0.37),
          speed: r.range(0.71, 1.75),
          seed: r() * 13,
        });
      }
      this.packets.push(packet);
    }
  }
  private vesicle(buf: Rods, p: V, radius: number, power: number) {
    const r = this.rng;
    bead(buf, p, radius, this.pre, 0.18 * power, 0, Kind.Vesicle);
    for (let j = 0; j < 39; j++) {
      const offset = randomDir(r);
      const pos = plus(p, offset, radius);
      bead(
        buf,
        pos,
        r.range(0.09, 0.23),
        j % 9 === 1 ? Label.Protein : this.pre,
        power * r.range(0.46, 0.98),
        0,
      );
      if (j % 2 === 0) bead(buf, plus(p, offset, radius * r() * 0.77), 0.102, Label.PSD, 0.49 * power, 0);
    }
  }
  draw(buf: Rods, seconds: number) {
    for (let i = 0; i < active.length; i++) {
      const x = active[i],
        y = surface(x, 0, -1),
        t = seconds - i * 0.73;
      const approach = ramp((t - 0.1) / 0.81),
        open = ramp((t - 0.96) / 0.34),
        collapse = ramp((t - 1.29) / 1.16);
      const radius = 2.04,
        centre = v(x, y - radius - 2.92 * (1 - approach), 0);
      // Follow a meridian through the opening pore. The lipid arc becomes
      // continuous with the terminal, then flattens back into its surface.
      for (let layer = -2; layer <= 2; layer++) {
        const z = layer * 0.81;
        const span = Math.sqrt(radius * radius - z * z);
        const angle = Math.PI - Math.asin((0.79 * open * span) / radius);
        let prev: V | undefined;
        for (let j = 0; j <= 52; j++) {
          const theta = (j / 26 - 1) * angle;
          const px = centre.x + sin(theta) * span;
          const py = centre.y - cos(theta) * span;
          const q = mix(
            v(px, py, z),
            v(x + (j / 26 - 1) * 2.25, surface(x + (j / 26 - 1) * 2.25, z, -1), z),
            collapse,
          );
          if (prev) {
            const grain = 0.74 + 0.23 * sin(j * 13 + layer * 41) + 0.07 * cos(j * 3 + layer);
            rod(buf, prev, q, 0.132, 0.14, this.pre, (0.98 - 0.09 * abs(layer)) * grain, 0);
            if (j % 4 === 0) bead(buf, q, 0.164, j % 13 === 0 ? Label.Protein : this.pre, grain, 0);
          }
          prev = q;
        }
        for (const sign of [-1, 1]) {
          const edge = x + sign * 2.33,
            inner = x + sign * open * span * 0.79;
          const a = v(edge, surface(edge, z, -1), z),
            b = v(inner, surface(inner, z, -1) - open * (1 - collapse) * 0.72, z);
          let cursor = a;
          for (let m = 1; m <= 8; m++) {
            const h = mix(a, b, m / 8);
            h.y += 0.093 * sin(m * 23 + layer * 7) * sin((Math.PI * m) / 8);
            rod(buf, cursor, h, 0.146, 0.14, this.pre, 0.61 + 0.23 * cos(m * 3 + layer), 0);
            cursor = h;
          }
          if (open > 0 && collapse < 1)
            rod(
              buf,
              b,
              v(inner, centre.y - Math.cos(angle) * span, z),
              0.14,
              0.14,
              this.pre,
              1 - collapse,
              0,
            );
        }
      }
      for (const g of this.packets[i]) {
        const u = sat((t - 1.07 - g.start) * g.speed);
        const a = plus(centre, v(sin(7 * g.seed + t) * 1.23, cos(g.seed * 31 + t) * 1.15, sin(g.seed * 11)));
        const p = u < 0.22 ? mix(a, g.p, ramp(u / 0.22)) : mix(g.p, g.to, ramp((u - 0.22) / 0.78));
        const brown = 0.33 * Math.sin(Math.PI * u);
        p.x += brown * sin(t * 15 + g.seed);
        p.y += brown * cos(t * 17 + g.seed * 3);
        const power = (0.77 + 0.52 * open) * (1 - ramp((t - 2.02 - g.start) / 0.81));
        if (power > 0) bead(buf, p, 0.104 + 0.023 * u, Label.Contact, power, 0);
      }
      const response = ramp((t - 1.36) / 0.56) * (1 - ramp((t - 2.14) / 1.2));
      if (response > 0)
        for (let j = 0; j < 38; j++) {
          const px = x + 4.1 * sin(j * 13.23),
            z = 2 * sin(j * 19);
          bead(
            buf,
            v(px, surface(px, z, 1) + 0.5 + Math.abs(sin(j * 3.78)) * 1.1, z),
            0.24,
            Label.Contact,
            response,
            0,
          );
        }
    }
  }
}
