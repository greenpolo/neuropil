/** The circuit, built offline by tools/circuit/build_circuit.py and shipped as one gzip file beside
 * the module (circuit.bin): reconstructed dendrites and MSN axons, synthesised interneuron axons, and
 * the synapses that touch detection and pruning leave in a real-density population. Sources and
 * licences are in the file's own `credits`. Coordinates are micrometres, soma-centred per template. */
import { type V, v } from './specimen';

/** Beside the built module; the dev server serves public/ at the root instead. */
const CIRCUIT_URL = import.meta.env.DEV ? '/circuit.bin' : new URL(/* @vite-ignore */ 'circuit.bin', import.meta.url).href;

export type Morph = {
  n: number;
  parent: Int32Array; // -1 for a stem root
  pos: Float32Array; // 3n, soma-centred
  rad: Float32Array;
  s: Float32Array; // path distance from the soma centre
};
export type Template = Morph & { name: string; nmo: number | null; kind: number; soma: number; licence: string };
export type Contact = { node: number; type: number; partner: number; mate: number };
export type CellRecord = {
  index: number;
  type: number;
  template: number;
  pos: V;
  quat: number[];
  axon: Morph;
  inputs: Contact[];
  outputs: Contact[];
};
export type Circuit = {
  templates: Template[];
  cells: CellRecord[];
  report: Record<string, unknown>;
  credits: string[];
  licence: string;
};
export const SOMA_NODE = 65535;

function tree(buf: ArrayBuffer, base: number, n: number, parent: number[], delta: number[], rad?: number[]): Morph {
  const off = new Uint16Array(buf, base + parent[0], n);
  const d = new Int8Array(buf, base + delta[0], 3 * n);
  const r = rad ? new Uint8Array(buf, base + rad[0], n) : undefined;
  const m: Morph = {
    n,
    parent: new Int32Array(n),
    pos: new Float32Array(3 * n),
    rad: new Float32Array(n),
    s: new Float32Array(n),
  };
  for (let i = 0; i < n; i++) {
    const p = off[i] ? i - off[i] : -1;
    m.parent[i] = p;
    const x = d[3 * i] / 8,
      y = d[3 * i + 1] / 8,
      z = d[3 * i + 2] / 8;
    if (p < 0) {
      m.pos.set([x, y, z], 3 * i);
      m.s[i] = Math.hypot(x, y, z);
    } else {
      m.pos[3 * i] = m.pos[3 * p] + x;
      m.pos[3 * i + 1] = m.pos[3 * p + 1] + y;
      m.pos[3 * i + 2] = m.pos[3 * p + 2] + z;
      m.s[i] = m.s[p] + Math.hypot(x, y, z);
    }
    m.rad[i] = r ? r[i] / 64 : 0.16;
  }
  return m;
}

function contacts(buf: ArrayBuffer, base: number, blob: number[], count: number, mates?: number[]): Contact[] {
  const view = new DataView(buf, base + blob[0], 4 * count);
  const mate = mates ? new Uint16Array(buf, base + mates[0], count) : undefined;
  const out: Contact[] = [];
  for (let i = 0; i < count; i++)
    out.push({
      node: view.getUint16(4 * i, true),
      type: view.getUint8(4 * i + 2),
      partner: view.getUint8(4 * i + 3),
      mate: mate ? mate[i] : 0,
    });
  return out;
}

function decode(buf: ArrayBuffer): Circuit {
  const head = new DataView(buf, 0, 8);
  if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== 'SNC1') throw Error('Not a circuit file');
  const len = head.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, len)));
  const base = 8 + len;
  const templates: Template[] = meta.templates.map(
    (t: { n: number; parent: number[]; delta: number[]; rad: number[] } & Template) => ({
      ...tree(buf, base, t.n, t.parent, t.delta, t.rad),
      name: t.name,
      nmo: t.nmo,
      kind: t.kind,
      soma: t.soma,
      licence: t.licence,
    }),
  );
  const cells: CellRecord[] = meta.cells.map(
    (
      c: {
        type: number;
        template: number;
        pos: number[];
        quat: number[];
        axon_n: number;
        axon: number[][];
        inputs: number[];
        n_in: number;
        outputs: number[];
        mates: number[];
        n_out: number;
      },
      index: number,
    ) => ({
      index,
      type: c.type,
      template: c.template,
      pos: v(c.pos[0], c.pos[1], c.pos[2]),
      quat: c.quat,
      axon: tree(buf, base, c.axon_n, c.axon[0], c.axon[1]),
      inputs: contacts(buf, base, c.inputs, c.n_in),
      outputs: contacts(buf, base, c.outputs, c.n_out, c.mates),
    }),
  );
  return { templates, cells, report: meta.report, credits: meta.credits, licence: meta.licence };
}

export async function loadCircuit(url = CIRCUIT_URL): Promise<Circuit> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw Error('Circuit unavailable: ' + res.status);
  // The file is gzip on disk; a server may add its own Content-Encoding, which fetch removes first.
  const bytes = new Uint8Array(await res.arrayBuffer());
  const gz = bytes[0] === 0x1f && bytes[1] === 0x8b;
  const raw = gz
    ? await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
    : bytes.buffer;
  return decode(raw);
}

/** Row-major rotation matrix from a unit quaternion (w, x, y, z), matching build_circuit.rot_matrices. */
export function rotation(q: number[]) {
  const [w, x, y, z] = q;
  return [
    1 - 2 * (y * y + z * z),
    2 * (x * y - z * w),
    2 * (x * z + y * w),
    2 * (x * y + z * w),
    1 - 2 * (x * x + z * z),
    2 * (y * z - x * w),
    2 * (x * z - y * w),
    2 * (y * z + x * w),
    1 - 2 * (x * x + y * y),
  ];
}
