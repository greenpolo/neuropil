/** Display LUTs, in channel order: jRGECO1a on the abundant projection neurons, a deep red with a low
 * maximum (its band through ET630/75m is already a near-pure red), so the bulk of the tissue recedes
 * behind the page's text; GCaMP6f on the scarce cells, a muted sea-glass teal chosen by eye; then the two synaptic tags. */
export const CHANNELS = [0.66, 0.035, 0.1, 0.3, 0.7, 0.64, 0.56, 0.51, 1, 1, 0.54, 0.75];
export const GAINS = [0.7, 0.74, 1.1, 0.9];
/** Transmitted light is a Golgi-Cox impregnation. Silver chromate fills a few whole neurons (soma, nucleus,
 * dendrites, spines; axons less often) and nothing else: no synaptic tags, no counterstain. A thick deposit
 * is black; a thin one lets a little red through, so fine and out-of-focus processes read brown-grey.
 * Optical density per unit of label, RGB: the first camera channel. */
export const GOLGI = [2.3, 2.6, 3.0];
/** What the impregnation fills, in label order (D1, D2, ChAT, PV, DA, PSD, Protein, Contact, Plastic, SST):
 * every neuron and its spines; the dopamine plexus at half strength; neither synaptic tag. */
export const GOLGI_STAIN = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
/** Axial weighting (um, Gaussian sigma). Inspection narrows the projected stack. */
export const OVERVIEW = 40;
export const INSPECTION = 17;
