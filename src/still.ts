/** No GPU: a single exposure, sampled from the same trees. Batch similar
 * circles of confusion into a few offscreen blits instead of filtering each
 * curve. No animation, event capture or WebGL-related dependencies here. */
import { Kind, fieldScale, type Neuron } from './specimen';
import { loadCircuit, type Circuit } from './data';
import { compose } from './anchor';
import { FLUOR_STAIN, TRANSMITTED } from './palette';
import { CHANNELS, GAINS, OVERVIEW } from './projection';
// The same dyes as the objective: emission tone-mapped on black, transmission through stain on the slide.
const css = (f: (k: number) => number) => `rgb(${[0, 1, 2].map((k) => Math.round(255 * Math.min(1, Math.max(0, f(k))))).join(',')})`;
const SLIDE = [0.984, 0.979, 0.96];
const GLOW = Array.from({ length: 10 }, (_, i) => {
  const ch = FLUOR_STAIN.slice(4 * i, 4 * i + 4).indexOf(1);
  return css((k) => CHANNELS[3 * ch + k] * (1 - Math.exp(-GAINS[ch] * 2.1)));
});
// 1.27 stands in for camera.frag's Beer-Lambert factor (1.53) at the light theme's exposure.
const INK = Array.from({ length: 10 }, (_, i) => css((k) => SLIDE[k] * Math.exp(-TRANSMITTED[3 * i + k] * 1.27)));
export function still(host: HTMLElement) {
  const canvas = document.createElement('canvas'),
    layer = document.createElement('canvas');
  const frame = canvas.getContext('2d'),
    ctx = layer.getContext('2d');
  if (!frame || !ctx) return;
  host.prepend(canvas);
  const band = host.classList.contains('ground--band');
  let circuit: Circuit | undefined;
  const draw = () => {
    const w = host.clientWidth,
      h = host.clientHeight,
      phone = w < 760;
    const scale = fieldScale(w);
    const dark = getComputedStyle(document.documentElement).colorScheme === 'dark';
    const tones = dark ? GLOW : INK;
    document.querySelector<HTMLElement>('.scalebar')?.style.setProperty('--bar', scale * 25 + 'px');
    canvas.width = layer.width = w;
    canvas.height = layer.height = h;
    const cells: Neuron[] = circuit
      ? compose(circuit, band ? 'band' : phone ? 'phone' : w < 1000 ? 'tablet' : 'desktop', w / scale, h / scale, false).cells
      : [];
    frame.clearRect(0, 0, w, h);
    // Batch the same axial window into three canvas passes. The per-segment gain
    // is continuous so there is no abrupt fade where the blur kernels change.
    for (const [lo, hi, sigma] of [[1.6, 3, 0.84], [0.8, 1.6, 0.39], [0, 0.8, 0.18]]) {
      const blur = Math.max(0.58, scale * sigma);
      ctx.clearRect(0, 0, w, h);
      ctx.lineCap = 'round';
      for (const cell of cells) {
        const a = cell.rods;
        for (let i = 0; i < a.length; i += 16) {
          const z = Math.abs(a[i + 2] + cell.pos.z) / OVERVIEW;
          if (z < lo || z >= hi || a[i + 13] > 0) continue;
          const kind = a[i + 11];
          const axon = kind === Kind.Axon;
          const x = scale * (cell.pos.x + a[i + 4]), y = scale * (cell.pos.y + a[i + 5]);
          const pad = scale * (a[i + 7] + 6);
          if (x < -pad || x > w + pad || y < -pad || y > h + pad) continue;
          const color = tones[a[i + 8]];
          ctx.strokeStyle = color;
          ctx.fillStyle = color;
          const power = axon ? 0.45 : kind === Kind.Spine ? 0.4 : 1;
          ctx.globalAlpha = Math.min(1, a[i + 9] * Math.exp(-0.5 * z * z) * power);
          ctx.beginPath();
          if (kind === Kind.Shaft || kind === Kind.Spine || (axon && a[i + 14] > 0)) {
            ctx.moveTo(scale * (cell.pos.x + a[i]), scale * (cell.pos.y + a[i + 1]));
            ctx.lineTo(x, y);
            ctx.lineWidth = Math.max(0.6, scale * (a[i + 3] + a[i + 7]));
            ctx.stroke();
          } else {
            const r = a[i + 7] * scale;
            ctx.ellipse(x, y, r, kind === Kind.Body ? 0.83 * r : r, a[i + 12], 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
      frame.globalAlpha = 0.93;
      frame.filter = `blur(${blur}px)`;
      frame.drawImage(layer, 0, 0);
    }
    const zone = document.querySelector(phone ? '.who' : '.about')?.getBoundingClientRect();
    if (zone || band) {
      frame.globalCompositeOperation = 'destination-out';
      frame.filter = 'blur(39px)';
      frame.globalAlpha = 0.97;
      if (zone)
        frame.fillRect(
          zone.x - 39,
          zone.y - host.getBoundingClientRect().top - 18,
          zone.width + 78,
          (document.querySelector('.about')?.getBoundingClientRect().bottom ?? h) - zone.y + 42,
        );
      else frame.fillRect(0, 0, 0.6 * w, h);
    }
    frame.globalCompositeOperation = 'destination-out';
    frame.filter = 'blur(12px)';
    frame.globalAlpha = 0.79;
    frame.fillRect(0, -12, w, 73);
    frame.fillRect(0, h - 40, w, 55);
    host.classList.add('is-ready', 'is-still');
  };
  const observer = new ResizeObserver(draw);
  observer.observe(host);
  document.addEventListener('nb-theme', draw);
  loadCircuit()
    .then((c) => {
      circuit = c;
      draw();
    })
    .catch(() => {});
}
