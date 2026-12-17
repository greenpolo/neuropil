<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/field-dark.webp">
  <source media="(prefers-color-scheme: light)" srcset="docs/field-light.webp">
  <img alt="Neurons in a simulated patch of nucleus accumbens, with the focus racking slowly through the tissue" src="docs/field-light.webp" width="100%">
</picture>

# neuropil

A patch of mouse nucleus accumbens under a simulated microscope, rendered live in the browser with
WebGL2. It is the background of [nashbaughman.com](https://nashbaughman.com).

- **Cells.** 24 labelled neurons built from real reconstructions, part of a population of 54,240
  placed at real density and wired by touch detection and pruning, after Snudda (Hjorth et al. 2021).
- **Optics.** Dark is widefield fluorescence: jRGECO1a and GCaMP6f in false colour, with PSD-95 and
  gephyrin tags, as a maximum-intensity projection with photon noise. Light is transmitted light
  through a Golgi-Cox stain.
- **Activity.** Izhikevich point neurons with conductance synapses and short-term depression,
  slowed so a spike can be watched travelling down an axon. [`src/activity.ts`](src/activity.ts)
  states where the model departs from biology.
- **Growth.** Click open tissue to plant a neuron. It grows toward nearby axons and wires in by
  the same touch rule.

## Run

```sh
npm install
npm run dev      # demo page
npm run build    # dist/: index.html, neuropil.js, circuit.bin
```

To put the field on another page, serve `neuropil.js` and `circuit.bin` side by side and add:

```html
<style>#ground { position: fixed; inset: 0; pointer-events: none } #ground canvas { width: 100%; height: 100% }</style>
<div id="ground"></div>
<script type="module" src="neuropil.js"></script>
```

The optional page elements it responds to (text to keep clear, a scale bar, a theme switch) are
listed at the top of [`src/index.ts`](src/index.ts); [`index.html`](index.html) has the styles for
the synapse marker and the close-up it opens.

## Data

`public/circuit.bin` is built offline by [`tools/circuit/build_circuit.py`](tools/circuit/build_circuit.py)
from these reconstructions (the exact files are in [`tools/circuit/sources.txt`](tools/circuit/sources.txt)):

| Cells | Source | Licence |
| --- | --- | --- |
| MSN dendrites | Park et al. 2025, *Nat Neurosci*, via [NeuroMorpho.Org](https://neuromorpho.org) (archive Yang_XW) | CC BY 4.0 |
| PV and SST interneurons | Yang lab, via NeuroMorpho.Org (archive Yang_XW) | CC BY 4.0 |
| Cholinergic interneuron | Hjorth et al. 2020, *PNAS*, via [EBRAINS](https://doi.org/10.25493/adrk-vjp) | CC BY-SA 4.0 |
| MSN axons | Peng et al. 2021, *Nature* (SEU-ALLEN), via [NeuroXiv](https://neuroxiv.org) | NeuroXiv terms |

Interneuron axons are synthesised from published statistics ([`tools/circuit/axon.py`](tools/circuit/axon.py)).
Put the reconstructions under `refs/` as laid out in the builder's docstring, then:

```sh
uv run --no-project --with numpy python -I tools/circuit/build_circuit.py
```

## Licence

Code: MIT. The network data in `public/circuit.bin` is CC BY-SA 4.0; the reconstructions in it keep
their own licences (table above), and the file carries the full credits.
