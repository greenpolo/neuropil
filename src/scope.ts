import { Cleft } from './cleft';
import objective from './shaders/objective.vert?raw';
import deposit from './shaders/objective.frag?raw';
import nanoVertex from './shaders/nano.vert?raw';
import nanoFragment from './shaders/nano.frag?raw';
import camera from './shaders/camera.frag?raw';
import { type Neuron, type Rods, type V, v } from './specimen';
import { RESPONSE, EMISSION, CHROMOGENS, FLUOR_STAIN, CHROMO_STAIN } from './palette';
import { CHANNELS, GAINS, OVERVIEW, INSPECTION, GOLGI, GOLGI_STAIN } from './projection';

/** Label density by Kind: shaft, soma, spine neck, axon, punctum, spine head, vesicle, nucleus. */
const DENSITY = [0.86, 0.13, 1.85, 1.76, 1.44, 1.32, 1, 0.078];
const EXPOSURE = { dark: 0.96, light: 0.72 };
const PHOTONS = { dark: 540, light: 16000 };
/** Transmitted-light camera channels: the Golgi deposit (DAB-labelled cleft structures render in it too), then the cleft tags' two other chromogens. */
const TRANSMITTED = [...GOLGI, ...CHROMOGENS.slice(3)];
const screen = `#version 300 es
out vec2 uv;
void main(){uv=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);gl_Position=vec4(2.*uv-1.,0,1);}`;
/** What an entry is for: the per-frame stream, a cell's arbor (static or rebuilt while it grows),
 * plain static rods, or the cleft's two buffers. */
type Role = 'extra' | 'cell' | 'static' | 'nanoStatic' | 'nanoStream';
export type Entry = { vao: WebGLVertexArrayObject; buffer: WebGLBuffer; n: number; c?: Neuron; role: Role };
function program(gl: WebGL2RenderingContext, vs: string, fs: string) {
  const p = gl.createProgram()!;
  for (const [type, source] of [
    [gl.VERTEX_SHADER, vs],
    [gl.FRAGMENT_SHADER, fs],
  ] as const) {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(p, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS))
    throw Error(
      (gl.getAttachedShaders(p) || []).map((s) => gl.getShaderInfoLog(s)).join(' ') + gl.getProgramInfoLog(p),
    );
  const u: Record<string, WebGLUniformLocation> = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i)!.name.replace('[0]', '');
    u[name] = gl.getUniformLocation(p, name)!;
  }
  return { p, u };
}
export class Scope {
  cleft?: Cleft;
  zoom = 0;
  release = 0;
  get depthWidth() {
    return OVERVIEW + (INSPECTION - OVERVIEW) * this.inspection;
  }
  get nanoScale() {
    const { width, height } = this.gl.canvas;
    return Math.min(width / 48, height / 45) / this.ratio;
  }
  open(cleft: Cleft) {
    this.cleft = cleft;
    this.release = 0;
    this.load(cleft.static, undefined, 'nanoStatic');
    cleft.static = [];
    this.load([], undefined, 'nanoStream');
  }
  close() {
    if (!this.cleft) return;
    for (const e of this.entries.filter((e) => e.role.startsWith('nano'))) this.unload(e);
    this.cleft = undefined;
    this.zoom = 0;
  }
  private objective;
  private nano;
  private camera;
  private target?: { tex: WebGLTexture; fbo: WebGLFramebuffer };
  /** Float render targets: false falls back to an 8-bit texture storing an eighth of the signal. */
  private float: boolean;
  private frame = 0;
  private entries: Entry[] = [];
  tilt = v();
  focus = 0;
  inspection = 0;
  light = false;
  zone = [0, 0, 0, 0];
  ratio = 1;
  constructor(
    public gl: WebGL2RenderingContext,
    public scale: number,
  ) {
    this.objective = program(gl, objective, deposit);
    this.nano = program(gl, nanoVertex, nanoFragment);
    this.camera = program(gl, screen, camera);
    this.float = !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));
  }
  private allocate(w: number, h: number): void {
    const gl = this.gl;
    if (this.target) {
      gl.deleteTexture(this.target.tex);
      gl.deleteFramebuffer(this.target.fbo);
    }
    const tex = gl.createTexture()!, fbo = gl.createFramebuffer()!;
    this.target = { tex, fbo };
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, Math.floor(Math.log2(Math.max(w, h))) + 1, this.float ? gl.RGBA16F : gl.RGBA8, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    if (this.float && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      this.float = false;
      return this.allocate(w, h);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  resize(w: number, h: number, keep = false) {
    const gl = this.gl;
    this.ratio = Math.min(devicePixelRatio, 1.75, Math.sqrt(2600000 / (w * h)));
    gl.canvas.width = Math.round(w * this.ratio);
    gl.canvas.height = Math.round(h * this.ratio);
    this.allocate(gl.canvas.width, gl.canvas.height);
    if (keep) return;
    for (const e of this.entries) {
      gl.deleteBuffer(e.buffer);
      gl.deleteVertexArray(e.vao);
    }
    this.entries = [];
  }
  load(data: Rods, c?: Neuron, role: Role = c ? 'cell' : 'static') {
    const gl = this.gl,
      vao = gl.createVertexArray()!,
      buffer = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    // A significant fraction of a cropped volume is outside the viewport. Discard
    // only static draw instances, never nodes from the contact/growth model. Leave
    // room for the PSF, plasticity and a mobile browser bar revealing more field.
    if (c && !c.movable && role === 'cell') {
      const px = this.scale * this.ratio;
      const pad = 16;
      const x0 = -pad - c.pos.x, y0 = -pad - c.pos.y;
      const x1 = gl.canvas.width / px + pad - c.pos.x;
      const extra = gl.canvas.width / this.ratio < 760 ? 180 / this.scale : 0;
      const y1 = gl.canvas.height / px + pad + extra - c.pos.y;
      let j = 0;
      for (let i = 0; i < data.length; i += 16) {
        if ((data[i] < x0 && data[i + 4] < x0) || (data[i] > x1 && data[i + 4] > x1) ||
            (data[i + 1] < y0 && data[i + 5] < y0) || (data[i + 1] > y1 && data[i + 5] > y1)) continue;
        if (j !== i) for (let k = 0; k < 16; k++) data[j + k] = data[i + k];
        j += 16;
      }
      data.length = j;
    }
    const upload = new Float32Array(data);
    gl.bufferData(gl.ARRAY_BUFFER, upload, gl.STATIC_DRAW);
    for (let i = 0; i < 4; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 64, i * 16);
      gl.vertexAttribDivisor(i, 1);
    }
    const entry: Entry = { vao, buffer, n: data.length / 16, c, role };
    this.entries.push(entry);
    return entry;
  }
  update(e: Entry, data: Rods) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, e.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
    e.n = data.length / 16;
  }
  unload(e: Entry) {
    const i = this.entries.indexOf(e);
    if (i < 0) return;
    this.entries.splice(i, 1);
    this.gl.deleteBuffer(e.buffer);
    this.gl.deleteVertexArray(e.vao);
  }
  /** The objective is telecentric: where a point lands does not depend on its depth. */
  project(p: V) {
    return v(p.x * this.scale, p.y * this.scale, p.z);
  }
  ray(p: V, z: number) {
    return v(p.x / this.scale, p.y / this.scale, z);
  }
  private stream(e: Entry, data: Rods) {
    e.n = data.length / 16;
    if (!e.n) return;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, e.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STREAM_DRAW);
  }
  render(time: number, dose: number, extra: Rods, age: (n: Neuron) => number, hover?: Neuron) {
    const gl = this.gl,
      { width: w, height: h } = gl.canvas;
    const micro = this.cleft;
    const blend = Math.min(1, Math.max(0, (this.zoom - 0.39) / 0.43));
    const point = micro?.link.joint || v();
    const theme = this.light ? 'light' : 'dark';
    const encode = this.float ? 1 : 1 / 8;
    const exposure = EXPOSURE[theme];
    const k = this.scale * this.ratio;
    gl.enable(gl.BLEND);
    // Fluorescence: per-channel maximum-intensity projection of the section stack. Brightfield: absorbance sums.
    const mip = !this.light;
    gl.blendEquation(mip ? gl.MAX : gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.clearColor(0, 0, 0, 0);
    const { p, u } = this.objective;
    gl.useProgram(p);
    gl.uniform2f(u.size, w, h);
    gl.uniform1f(u.focus, this.focus);
    gl.uniform1f(u.scale, k);
    gl.uniform1f(u.time, time);
    gl.uniform1f(u.dose, dose);
    gl.uniform1f(u.inspect, this.inspection);
    gl.uniform1f(u.widthZ, this.depthWidth);
    gl.uniform1f(u.bright, +this.light);
    gl.uniform1f(u.mip, +mip);
    // Fluorescence: which detection channel each label emits into. Transmitted light: what the Golgi deposit fills.
    gl.uniform4fv(u.stain, this.light ? GOLGI_STAIN : FLUOR_STAIN);
    gl.uniform1fv(u.response, RESPONSE);
    gl.uniform1fv(u.emission, EMISSION);
    gl.uniform1fv(u.density, DENSITY);
    gl.uniform3f(u.point, point.x, point.y, point.z);
    gl.uniform1f(u.zoom, this.zoom);
    gl.uniform1f(u.transmission, (1 - blend) * encode);
    const cells = this.entries.filter((e) => !e.role.startsWith('nano'));
    if (micro && blend > 0)
      for (const e of this.entries)
        if (e.role === 'nanoStream') {
          const buf: Rods = [];
          micro.draw(buf, this.release);
          this.stream(e, buf);
        }
    for (const e of cells) if (e.role === 'extra') this.stream(e, extra);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target!.fbo);
    gl.viewport(0, 0, w, h);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (blend < 1) {
      for (const e of cells) {
        if (!e.n) continue;
        const c = e.c;
        gl.bindVertexArray(e.vao);
        gl.uniform2f(u.origin, c?.pos.x || 0, c?.pos.y || 0);
        gl.uniform1f(u.z, c?.pos.z || 0);
        gl.uniform2f(u.lag, c?.trailing.x || 0, c?.trailing.y || 0);
        gl.uniform2f(u.tail, c ? c.distal.x + c.pull.x : 0, c ? c.distal.y + c.pull.y : 0);
        gl.uniform1f(u.age, c ? age(c) : 99);
        gl.uniform1f(u.hover, c && c === hover ? 1 : 0);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, e.n);
      }
    }
    gl.activeTexture(gl.TEXTURE0);
    // The cleft is a different instrument (an electron-microscope-like reconstruction): drawn sharp,
    // brightest-wins, over the optical image as the zoom hands over to it.
    if (micro && blend > 0) {
      const n = this.nano;
      gl.useProgram(n.p);
      gl.blendEquation(gl.MAX);
      gl.uniform2f(n.u.size, w, h);
      gl.uniform2f(n.u.tilt, this.tilt.x, this.tilt.y);
      gl.uniform1f(n.u.time, time);
      gl.uniform1f(n.u.dose, dose);
      gl.uniform4fv(n.u.dyes, this.light ? CHROMO_STAIN : FLUOR_STAIN);
      gl.uniform1fv(n.u.response, RESPONSE);
      gl.uniform1f(n.u.zoom, this.zoom);
      gl.uniform1f(n.u.nanoScale, this.nanoScale * this.ratio);
      gl.uniform1f(n.u.transmission, (blend * encode) / exposure);
      gl.uniform1f(n.u.age, 99);
      gl.uniform1f(n.u.hover, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.target!.fbo);
      gl.viewport(0, 0, w, h);
      for (const e of this.entries) {
        if (!e.role.startsWith('nano') || !e.n) continue;
        gl.bindVertexArray(e.vao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, e.n);
      }
      gl.blendEquation(gl.FUNC_ADD);
    }
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.bindTexture(gl.TEXTURE_2D, this.target!.tex);
    gl.generateMipmap(gl.TEXTURE_2D);
    const cam = this.camera;
    gl.useProgram(cam.p);
    gl.uniform1f(cam.u.light, +this.light);
    gl.uniform1f(cam.u.zoom, this.zoom);
    gl.uniform1f(cam.u.inspect, this.inspection);
    gl.uniform2f(cam.u.size, w / this.ratio, h / this.ratio);
    gl.uniform2f(cam.u.pixels, w, h);
    gl.uniform4fv(cam.u.clearZone, this.zone);
    gl.uniform1f(cam.u.compact, +(w / this.ratio < 760));
    gl.uniform1f(cam.u.frame, (this.frame = (this.frame + 1) % 997));
    gl.uniform1f(cam.u.exposure, exposure / encode);
    // Scattered emission is a fluorescence effect; an absorbing stain casts no glow.
    gl.uniform1f(cam.u.halo, this.light ? 0 : 0.09 + 0.16 * blend);
    gl.uniform1f(cam.u.haloLod, Math.log2(Math.max(2, 3.2 * k)));
    gl.uniform1f(cam.u.photons, PHOTONS[theme]);
    gl.uniform3fv(cam.u.channels, this.light ? TRANSMITTED : CHANNELS);
    gl.uniform4fv(cam.u.gains, GAINS);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
