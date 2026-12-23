# Changelog

## 2.0.0 (2026-12-23)

- Fourier support classes by distance to the nearest sampled plane (five in-range classes, three wedge classes).
- Class-resolved FSC against the ground truth and from half sets, with the C_ref conversion.
- Geometry-calibrated Wiener deconvolution (`--method deconv`), calibrated per radial shell and support class on a phantom matched in tilt angles, pixel size, thickness, CTF (`--ctf flip|none|signed`) and dose (`--dose`); tiled filtering for non-cubic tomograms.
- Realistic simulation benchmark: analytic projections, CTF, exposure filtering, independent half-dose noise; parameters chosen on development phantoms and scored on held-out phantoms.
- Real-data pipeline (CryoET Data Portal, pytom-match-pick template matching, AP scoring) and results.
- Unit tests.

## 1.0

- Original geometry-attenuation filter.
