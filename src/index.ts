/** Mounts the field into the page's #ground element: a WebGL2 canvas, or a still image where WebGL2
 * is unavailable. The host page may also provide (all optional):
 * - `#ground.ground--band`: a short decorative strip; no interaction and no synapses.
 * - `.about` (`.who` below 760 px wide): the text block. The field keeps a clear zone behind it.
 * - `.lead`: the content made inert while exploring.
 * - `.scalebar`: a button; its CSS variable --bar is set to 25 µm in pixels. Clicking it toggles
 *   exploring: the depth of field narrows and a focus slider appears beside it.
 * - `<html data-theme="light|dark">` (else prefers-color-scheme), with an `nb-theme` event on change.
 * - `<html data-dose="n">`: the starting dose (spine growth).
 * `window.NB_GROUND` offers dose(n), somas(), plant(x, y), fire(i) and circuit(); with ?measure in
 * the URL, also focus(z), the live tissue and the scope. */
import { still } from './still';
import { makeRng } from './rng';
import { Scope } from './scope';
import { Neuron, plexus, fieldScale, v, mix, dist, sub, plus, type V } from './specimen';
import { Tissue, wire, type Link } from './plasticity';
import { Cleft } from './cleft';
import { loadCircuit, type Circuit } from './data';
import { compose, puncta, type Anchor } from './anchor';
import { Seedling } from './seed';

function mount(host: HTMLElement) {
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    powerPreference: 'low-power',
  });
  if (!gl) return still(host);
  const measure = new URLSearchParams(location.search).has('measure');
  let scope: Scope;
  try {
    scope = new Scope(gl, 2);
  } catch (error) {
    console.warn('Objective unavailable', error);
    return still(host);
  }
  host.append(canvas);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const band = host.classList.contains('ground--band');
  let tissue: Tissue,
    w = 0,
    h = 0,
    time = 0,
    dose = 0,
    level = Number(document.documentElement.dataset.dose || 0);
  let target = v(),
    pointer: V | undefined,
    hover: Neuron | undefined,
    circuit: Circuit | undefined,
    rates = { inPerUm: 0.1, outPerUm: 0.02 };
  let drag: { c: Neuron; from: V; offset: V; id: number; start: V; changed: boolean } | undefined;
  const spots = new Map<Neuron, HTMLDivElement>();
  const bar = document.querySelector<HTMLElement>('.scalebar');
  const about = document.querySelector<HTMLElement>('.lead');
  let exploring = false,
    depth = 0;
  function fineFocus(control: HTMLElement, content: HTMLElement) {
    const footer = control.parentElement!;
    const panel = document.createElement('label');
    panel.className = 'fine-focus';
    panel.innerHTML = `<span>Focus</span><input type="range" min="-60" max="85" value="0" aria-label="Focal depth"><output>0 µm</output>`;
    const slider = panel.querySelector('input')!,
      out = panel.querySelector('output')!;
    footer.append(panel);
    control.setAttribute('aria-pressed', 'false');
    control.setAttribute('aria-label', '25 micrometres · Explore tissue');
    control.title = 'Explore tissue';
    const change = () => {
      depth = slider.valueAsNumber;
      out.textContent = (depth > 0 ? '+' : '') + depth + ' µm';
      slider.setAttribute('aria-valuetext', depth + ' micrometres');
      wake();
    };
    slider.oninput = change;
    const toggle = () => {
      if (lost || reduced.matches || scope.cleft) return;
      exploring = !exploring;
      document.documentElement.classList.toggle('exploring', exploring);
      content.inert = exploring;
      control.setAttribute('aria-pressed', String(exploring));
      control.title = exploring ? 'Return to profile' : 'Explore tissue';
      control.setAttribute('aria-label', '25 micrometres · ' + control.title);
      if (exploring) {
        slider.focus({ preventScroll: true });
        target = v();
      } else {
        control.focus({ preventScroll: true });
        slider.value = '0';
      }
      change();
    };
    let delay = 0,
      clicks = 0;
    control.addEventListener('click', (e) => {
      if (e.detail === 0) {
        toggle();
        return;
      }
      clearTimeout(delay);
      clicks++;
      delay = window.setTimeout(() => {
        if (clicks === 1) toggle();
        clicks = 0;
      }, 420);
    });
    window.addEventListener('keydown', (e) => {
      if (!lost && !scope.cleft && e.key === 'Escape' && exploring) toggle();
    });
    reduced.addEventListener('change', () => {
      if (reduced.matches && exploring) {
        slider.value = '0';
        change();
        control.title = 'Explore tissue';
        control.setAttribute('aria-pressed', 'false');
        control.setAttribute('aria-label', '25 micrometres · Explore tissue');
        exploring = false;
        content.inert = false;
        document.documentElement.classList.remove('exploring');
        depth = scope.focus = scope.inspection = 0;
      }
    });
  }
  if (bar && about && !band) fineFocus(bar, about);
  const markers = new Map<Link, HTMLButtonElement>();
  const dialog = document.createElement('dialog');
  dialog.className = 'objective';
  dialog.setAttribute('aria-label', 'Synaptic cleft');
  dialog.innerHTML = `<div><span>Synaptic cleft</span><button type="button" autofocus aria-label="Return to tissue">×</button></div>
    <div><span class="nano-scale"><i></i>50 nm</span><button type="button" class="replay">Replay release</button></div>`;
  const replay = dialog.querySelector<HTMLButtonElement>('.replay')!;
  document.body.append(dialog);
  let entering = false,
    released = false,
    zoomClock = 0,
    previousTap = -1;
  const leave = () => {
    entering = false;
    wake();
  };
  dialog.querySelector('button')!.onclick = leave;
  dialog.oncancel = (e) => {
    e.preventDefault();
    leave();
  };
  dialog.onpointermove = (e) => {
    if (e.pointerType === 'mouse') {
      target = v((e.clientX / w - 0.5) * 0.44, (e.clientY / h - 0.5) * 0.44);
      wake();
    }
  };
  dialog.onpointerup = (e) => {
    if ((e.target as Element).closest('button')) return;
    const now = performance.now();
    if (previousTap > 0 && now - previousTap < 450 && scope.cleft) {
      tissue.fire(scope.cleft.link.a);
      released = true;
      scope.release = -0.16;
      previousTap = -1;
      wake();
    } else previousTap = now;
  };
  replay.onclick = () => {
    if (released) {
      scope.release = 0;
      last = performance.now();
      wake();
    }
  };
  function mark(link: Link) {
    const button = document.createElement('button');
    button.className = 'junction';
    button.type = 'button';
    button.setAttribute('aria-label', 'Magnify this synapse');
    button.onclick = () => {
      if (scope.cleft || !link.syn) return;
      scope.open(new Cleft(link));
      entering = true;
      zoomClock = 0;
      target = v();
      pointer = undefined;
      released = Number.isFinite(tissue.net.lastRelease(link.syn));
      previousTap = -1;
      dialog.style.setProperty('--nm', scope.nanoScale * 5 + 'px');
      document.body.classList.add('close-focus');
      dialog.showModal();
      wake();
    };
    host.insertAdjacentElement('afterend', button);
    markers.set(link, button);
    return button;
  }
  function resetLens() {
    leave();
    document.body.classList.remove('close-focus');
    scope.close();
    zoomClock = 0;
    dialog.close();
    for (const button of markers.values()) button.remove();
    markers.clear();
  }
  function layout() {
    if (lost) return;
    const r = host.getBoundingClientRect(),
      mobile = r.width < 760;
    const text = document.querySelector(mobile ? '.who' : '.about')?.getBoundingClientRect();
    if (text) {
      const bottom =
        (document.querySelector('.about')?.getBoundingClientRect().bottom || text.bottom) - r.top;
      const top = text.top - r.top;
      scope.zone = [text.x + text.width / 2 - r.left, (top + bottom) / 2, text.width / 2, (bottom - top) / 2];
    } else scope.zone = [0, r.height * 0.56, r.width * 0.58, r.height * 0.38];
    if (w === r.width && h === r.height) return;
    // Mobile URL bars and late font metrics must not erase a connection.
    if (w === r.width && mobile && h && Math.abs(h - r.height) < 180) {
      h = r.height;
      scope.resize(w, h, true);
      return;
    }
    if (scope.cleft || markers.size) resetLens();
    w = r.width;
    h = r.height;
    scope.scale = fieldScale(w);
    scope.resize(w, h);
    scope.load([], undefined, 'extra');
    bar?.style.setProperty('--bar', scope.scale * 25 + 'px');
    const W = w / scope.scale,
      H = h / scope.scale,
      rand = makeRng(776);
    const cells: Anchor[] = [];
    let links: Link[] = [];
    drag = undefined;
    hover = undefined;
    for (const el of spots.values()) el.remove();
    spots.clear();
    if (circuit) {
      const kind = band ? 'band' : mobile ? 'phone' : w < 1000 ? 'tablet' : 'desktop';
      const patch = compose(circuit, kind, W, H, !band);
      cells.push(...patch.cells);
      if (!band) links = wire(cells, patch.byIndex);
      for (const c of cells) {
        puncta(c, c.record!.inputs, (i) => patch.byIndex.has(i));
        scope.load(c.rods, c);
        c.rods = [];
        if (!band) grab(c);
      }
      const rep = circuit.report as Record<string, number>;
      rates = { inPerUm: rep['SPN inputs per um dendrite'] ?? 0.1, outPerUm: rep['SPN outputs per um axon'] ?? 0.02 };
    }
    scope.load(plexus(W, H, rand));
    tissue = new Tissue(cells, scope, links, rates, mobile ? 2 : 4);
  }
  const local = (e: PointerEvent) => {
    const r = host.getBoundingClientRect();
    return v(e.clientX - r.x, e.clientY - r.y);
  };
  let tap: Neuron | undefined,
    tapped = 0;
  function grab(c: Neuron) {
    const hit = document.createElement('div');
    hit.className = 'soma';
    hit.style.cssText = `position:absolute;top:0;left:0;pointer-events:auto;touch-action:none;border-radius:50%;cursor:${c.movable ? 'grab' : 'pointer'};user-select:none;width:${Math.max(44, c.radius * scope.scale * 2.35)}px;aspect-ratio:1`;
    hit.onpointerenter = () => {
      hover = c;
      wake();
    };
    hit.onpointerleave = () => {
      hover = undefined;
      wake();
    };
    hit.onpointerdown = (e) => {
      if (drag || e.button !== 0 || reduced.matches) return;
      e.preventDefault();
      hit.setPointerCapture(e.pointerId);
      if (c.movable) hit.style.cursor = 'grabbing';
      drag = {
        c,
        id: e.pointerId,
        from: c.pos,
        start: local(e),
        offset: sub(c.pos, scope.ray(local(e), c.pos.z)),
        changed: false,
      };
      pointer = undefined;
      wake();
    };
    hit.onpointermove = (e) => {
      if (!drag || drag.id !== e.pointerId || !c.movable) return;
      if (!drag.changed && dist(local(e), drag.start) < 4) return;
      drag.changed = true;
      const q = local(e);
      q.x = Math.max(19, Math.min(w - 19, q.x));
      q.y = Math.max(22, Math.min(h - 22, q.y));
      c.target = plus(scope.ray(q, c.pos.z), drag.offset);
      c.moving = true;
    };
    hit.onlostpointercapture =
      hit.onpointercancel =
      hit.onpointerup =
        (e) => {
          if (!drag || drag.id !== e.pointerId) return;
          hit.style.cursor = c.movable ? 'grab' : 'pointer';
          if (drag.changed) {
            tissue.moved(c, drag.from);
            tap = undefined;
          } else if (e.type === 'pointerup') {
            const now = performance.now();
            if (tap === c && now - tapped < 410) {
              tissue.fire(c);
              tap = undefined;
              activeUntil = now + 3500;
            } else {
              tap = c;
              tapped = now;
            }
          }
          drag = undefined;
          wake();
        };
    host.append(hit);
    spots.set(c, hit);
  }
  // Planting: one click or tap on open tissue. A second tap within 300 ms is a double-tap, not a plant.
  let press: { x: number; y: number; t: number; id: number } | undefined,
    planting = 0;
  const open = (e: PointerEvent) =>
    !band &&
    !lost &&
    !reduced.matches &&
    !scope.cleft &&
    !!circuit &&
    e.isPrimary &&
    e.button === 0 &&
    !(e.target as Element).closest(
      'a,button,input,label,select,textarea,summary,dialog,nav,header,footer,.about,.lead,.who,.soma,.junction,[contenteditable]',
    );
  function plant(q: V) {
    const z = scope.focus + (Math.random() - 0.5) * 10;
    const s = tissue.plant(scope.ray(q, z));
    grab(s);
    activeUntil = performance.now() + 1500;
    wake();
    return s;
  }
  window.addEventListener('pointerdown', (e) => {
    press = open(e) ? { ...local(e), t: performance.now(), id: e.pointerId } : undefined;
  });
  window.addEventListener('pointerup', (e) => {
    const p = press;
    press = undefined;
    if (!p || p.id !== e.pointerId || !open(e)) return;
    const q = local(e);
    if (Math.hypot(q.x - p.x, q.y - p.y) > 8 || performance.now() - p.t > 650) return;
    if (String(getSelection() || '').length) return;
    if (planting) {
      clearTimeout(planting);
      planting = 0;
      return;
    }
    planting = window.setTimeout(() => {
      planting = 0;
      plant(q);
    }, 300);
  });
  let shown = false;
  const ready = () => {
    if (shown) return;
    shown = true;
    host.classList.add('is-ready');
  };
  loadCircuit()
    .then((c) => {
      circuit = c;
      w = 0;
      layout();
      draw(0);
      ready();
      wake();
    })
    .catch((error) => {
      console.warn('Circuit unavailable', error);
      ready();
    });
  setTimeout(ready, 2500);
  function theme() {
    scope.light = !(document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === 'dark'
      : matchMedia('(prefers-color-scheme:dark)').matches);
  }
  let activeUntil = 0,
    last = 0,
    id = 0,
    alarm = 0,
    visible = true,
    lost = false;
  function draw(dt: number) {
    if (lost) return;
    time += dt;
    dose += (level - dose) * (1 - Math.exp(-dt * 0.95));
    scope.inspection += (Number(exploring) - scope.inspection) * (1 - Math.exp(-dt * 5.7));
    scope.focus += (depth - scope.focus) * (1 - Math.exp(-dt * 7));
    scope.tilt = mix(scope.tilt, target, 1 - Math.exp(-dt * 3.5));
    if (scope.cleft) {
      zoomClock = Math.min(1, Math.max(0, zoomClock + (entering ? 1 : -1) * dt * 0.95));
      scope.zoom = zoomClock * zoomClock * (3 - 2 * zoomClock);
      if (!entering && zoomClock < 0.42) document.body.classList.remove('close-focus');
      if (!entering && !zoomClock) {
        scope.close();
        dialog.close();
        target = v();
      }
      if (released && zoomClock === 1) scope.release = Math.min(6, scope.release + dt);
      const prompt = released
        ? 'Replay release'
        : matchMedia('(pointer:coarse)').matches
          ? 'Double-tap tissue to fire'
          : 'Double-click tissue to fire';
      if (replay.textContent !== prompt) replay.textContent = prompt;
      replay.disabled = !released;
    }
    const extra = tissue.step(dt, dose, pointer, hover);
    for (const [link, button] of markers) {
      if (!tissue.links.includes(link)) {
        button.remove();
        markers.delete(link);
      }
    }
    // A soma outside the optical section neither intercepts taps nor obscures contacts.
    const somaDepth = 1.35 * scope.depthWidth;
    // One inspectable junction, not a constellation of UI over the page.
    // A newly established contact takes priority over a distant relay.
    let winner: Link | undefined,
      best = -Infinity;
    for (const l of tissue.links) {
      if (!l.syn) continue;
      const release = tissue.net.lastRelease(l.syn),
        p = scope.project(l.joint);
      if (!l.recruited && tissue.net.time - release > 9) continue;
      if (
        reduced.matches ||
        p.x < 23 ||
        p.x > w - 23 ||
        p.y < 74 ||
        p.y > h - 57 ||
        Math.abs(p.z - scope.focus) > 1.55 * scope.depthWidth
      )
        continue;
      if (!exploring) {
        if (w < 760 && (p.y > scope.zone[1] - scope.zone[3] - 22 || (p.x < w * 0.43 && p.y > 92))) continue;
        if (
          Math.abs(p.x - scope.zone[0]) < scope.zone[2] + 22 &&
          Math.abs(p.y - scope.zone[1]) < scope.zone[3] + 22
        )
          continue;
      }
      if (
        tissue.all.some((c) => {
          if (Math.abs(c.pos.z - scope.focus) > somaDepth) return false;
          const center = scope.project(c.pos);
          return Math.hypot(center.x - p.x, center.y - p.y) < 36;
        })
      )
        continue;
      const score =
        (l.recruited ? 1 : 0) +
        Math.exp((Math.max(l.syn.born, release) - tissue.net.time) / 8) -
        0.001 * Math.abs(p.z - scope.focus);
      if (score > best) {
        best = score;
        winner = l;
      }
    }
    if (scope.cleft) winner = scope.cleft.link;
    if (winner && !markers.has(winner)) mark(winner);
    for (const [link, button] of markers) {
      button.hidden = link !== winner;
      button.style.display = button.hidden ? 'none' : '';
      if (button.hidden) continue;
      const p = scope.project(link.joint);
      button.style.transform = `translate(${p.x}px,${p.y}px) translate(-50%,-50%)`;
    }
    scope.render(time, dose, extra, tissue.age, hover);
    for (const [c, hit] of spots) {
      if (c instanceof Seedling && !tissue.seeds.includes(c)) {
        hit.remove();
        spots.delete(c);
        continue;
      }
      if (c.movable !== (hit.style.cursor === 'grab' || hit.style.cursor === 'grabbing') && !drag) hit.style.cursor = c.movable ? 'grab' : 'pointer';
      const p = scope.project(c.pos);
      hit.style.transform = `translate(${p.x}px,${p.y}px) translate(-50%,-50%)`;
      hit.style.display = reduced.matches || Math.abs(p.z - scope.focus) > somaDepth ? 'none' : 'block';
    }
  }
  function wake() {
    clearTimeout(alarm);
    if (!lost && !id && !document.hidden && visible && !reduced.matches) id = requestAnimationFrame(tick);
  }
  function tick(now: number) {
    id = 0;
    if (lost || !visible || reduced.matches || document.hidden) return;
    const hot =
      (scope.cleft && (!entering || zoomClock < 1 || (released && scope.release < 5.2))) ||
      Math.abs(depth - scope.focus) > 0.12 ||
      Math.abs(+exploring - scope.inspection) > 0.01 ||
      drag ||
      now < activeUntil ||
      tissue.seeds.some((c) => c.moving) ||
      tissue.net.busy ||
      tissue.links.some((l) => !l.syn);
    const growing = (pointer && tissue.extending) || tissue.growing;
    const cadence = hot
      ? 15
      : (!scope.cleft && growing) || Math.abs(level - dose) > 0.03 || dist(target, scope.tilt) > 0.001
        ? 32
        : 138;
    if (now - last >= cadence) {
      draw(Math.min(0.18, (now - last) / 1000));
      last = now;
    }
    if ((band || scope.cleft) && cadence > 50) {
      last = now;
      return;
    }
    if (cadence > 50) alarm = window.setTimeout(wake, Math.max(1, last + cadence - performance.now() - 8));
    else wake();
  }
  canvas.addEventListener('webglcontextlost', () => {
    lost = true;
    resetLens();
    canvas.remove();
    for (const el of spots.values()) el.remove();
    document.documentElement.classList.remove('exploring');
    if (about) about.inert = false;
    still(host);
  });
  document.addEventListener('nb-theme', () => {
    theme();
    draw(0);
  });
  window.addEventListener('pointermove', (e) => {
    if (scope.cleft || e.pointerType !== 'mouse' || drag || reduced.matches || band) return;
    const q = local(e);
    pointer = (e.target as Element).closest('a,button,.about,header,footer') ? undefined : q;
    wake();
  });
  document.documentElement.addEventListener('pointerleave', () => {
    pointer = undefined;
    target = v();
  });
  document.addEventListener('visibilitychange', () => {
    last = performance.now();
    wake();
  });
  reduced.addEventListener('change', () => {
    if (reduced.matches) {
      resetLens();
      drag = undefined;
      hover = undefined;
      target = scope.tilt = v();
    }
    pointer = undefined;
    draw(0);
    wake();
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    wake();
  }).observe(host);
  new ResizeObserver(() => {
    layout();
    draw(0);
  }).observe(host);
  document.fonts.ready.then(() => {
    layout();
    draw(0);
  });
  theme();
  layout();
  draw(0);
  wake();
  Object.assign(window, {
    NB_GROUND: {
      dose: (n: number) => {
        level = n;
        wake();
      },
      somas: () => tissue.all.map((c) => scope.project(c.pos)),
      plant: (x: number, y: number) => {
        const s = plant(v(x, y));
        return () => ({ clock: s.clock, done: s.done, locked: s.locked, links: tissue.links.filter((l) => l.a === s || l.b === s).length });
      },
      fire: (i: number) => tissue.fire(tissue.all[i]),
      circuit: () => circuit?.report,
      scope: measure ? scope : undefined,
      /** Measure only: rack the focus to z (um) and hold it there. */
      focus: measure
        ? (z: number) => {
            depth = scope.focus = z;
            wake();
          }
        : undefined,
      get tissue() {
        return measure ? tissue : undefined;
      },
    },
  });
}
const host = document.getElementById('ground');
if (host) mount(host);
