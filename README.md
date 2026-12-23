# GeoFilter-ET 2.0

Acquisition-geometry-aware analysis and filtering of cryo-electron tomograms reconstructed by weighted back-projection (WBP).

GeoFilter-ET takes the tilt angles and tilt-axis direction of a single-axis tilt series and maps the Fourier support of the tomogram: for every Fourier voxel, whether it lies in the missing wedge and how far it is from the nearest sampled central plane. It uses this map to:

1. **classify Fourier space** into eight support classes (five by distance to the nearest plane, three inside the wedge);
2. **measure signal per class**, as half-set FSC or, in simulation, FSC against the ground truth; this exposes where half-set FSC overstates fidelity;
3. **filter tomograms**, most usefully by a *geometry-calibrated Wiener deconvolution* whose transfer is measured per radial shell and support class on a calibration phantom with the same tilt angles, pixel size, CTF and dose.

This repository accompanies the manuscript:

> E. Elumalai, K.K. Gupta. *Tilt-series acquisition geometry locates the artefacts of weighted back-projection: a blind spot of half-set FSC and geometry-calibrated Wiener deconvolution for cryo-electron tomography.* Submitted to Ultramicroscopy (2026).

## Main results

**Simulation** (192³ phantoms with analytic projections, CTF, exposure filtering and independent half-dose noise; parameters chosen on development phantoms, scored on held-out phantoms):

- WBP voxels more than about one Fourier voxel from a sampled plane carry ringing that is anti-correlated with the specimen (true FSC −0.31 at q = 0.3–0.6).
- Half-set FSC repeats these deterministic artefacts. Converted to the expected correlation with the truth (C_ref = √(2F/(1+F))), it overstates fidelity by 0.94 ± 0.08 in the inter-plane gaps and by 0.56–0.68 in the missing wedge.
- Attenuation-only geometry filters gain at most 0.4% NRMSE over an equally tuned Gaussian.
- Geometry-calibrated deconvolution lowers NRMSE by 6.4–10.6% against the tuned Gaussian and by 1.5–3.3% against radial-only deconvolution at SNR ≥ 1 with 2–3° tilt steps. A wrong-axis control removes the gain. There is no gain at SNR 0.1 or with 5° steps.

**Experimental data** (*S. pombe* lamellae, EMPIAR-10988 via CryoET Data Portal datasets 10000 and 10001):

- The wedge predicted from the tilt angles holds 3–5% of the in-range power, against 40–48% for the orthogonal axis.
- In ribosome template matching (pytom-match-pick, EMD-14418 template) against the Portal's ground-truth annotations on four held-out tomograms (4,850 ribosomes), geometry deconvolution matched the unfiltered tomogram (mean AP 0.642) and conventional filters, whereas a wrong tilt axis cost 0.14 AP in every tomogram.

## Install

```bash
git clone https://github.com/krishnakantgupta-ai/GeoFilter-ET.git
cd GeoFilter-ET
pip install -e .                 # numpy, scipy, mrcfile
pip install -e ".[figures,test]"
pytest -q                        # 9 unit tests
```

Python ≥ 3.9.

## Command-line use

```bash
# Support statistics for a tilt scheme
geofilter-et --tlt TOMO.tlt --axis 90 --report --size 256

# Geometry-calibrated deconvolution of a WBP tomogram (tilt axis along y),
# with the settings used for the defocus dataset in the manuscript
geofilter-et --tomo TOMO.mrc --tlt TOMO.tlt --axis 90 --method deconv --scheme geometry \
    --sigma 0.8 --eps 0.03 --tile 256 --overlap 32 --thickness 200 \
    --ctf flip --defocus 4 --dose 3.05 -o TOMO_deconv.mrc
```

`--scheme radial` gives radial-only deconvolution; `--axis 0` with a y-axis acquisition is the wrong-axis control. `--ctf none` suits phase-plate data. Run `geofilter-et --help` for all options.

## Repository layout

| Path | Contents |
|---|---|
| `geofilter_et/` | The package: support geometry, filters, calibration and deconvolution, simulation, metrics, CLI |
| `tests/` | Unit tests |
| `scripts/` | Simulation benchmark, deconvolution benchmark, class-resolved FSC (`fsc_blindspot_cref.py`), figures |
| `cdac/` | Real-data pipeline for a SLURM GPU cluster: Portal download and cropping, filtering, template matching, scoring (see `cdac/RUN_ON_CDAC.md`) |
| `results/tables/` | Simulation results behind Tables 1–2 and Supplementary Table S1 |
| `results/template_matching/` | Template-matching AP and best F1 for development and test tomograms (Table 3, Supplementary Table S2) |
| `results/figures/` | Manuscript figures |

## Reproducing the manuscript

```bash
python scripts/benchmark.py bench.pkl                  # simulation benchmark, all methods (hours on a CPU node)
python scripts/analyse.py bench.pkl results/tables     # summary tables
python scripts/deconv_benchmark.py deconv.pkl          # calibrated deconvolution
python scripts/fsc_blindspot_cref.py results/tables/fsc_blindspot_cref_by_class.csv
python scripts/figures.py results/tables results/figures
```

The real-data steps are in `cdac/RUN_ON_CDAC.md`.

## Version history

- **2.0.0** (2026): support classes by distance to the nearest plane, class-resolved FSC, calibrated Wiener deconvolution, realistic simulation benchmark, real-data template-matching validation. See `CHANGELOG.md`.
- **1.0** : original geometry-attenuation filter (tag `v1.0`).

## Citation

Please cite the software through its Zenodo DOI (see the badge or `CITATION.cff`) and the accompanying article once published.

## Licence

MIT, see `LICENSE`.

## Acknowledgements

Computations used the Bioinformatics Resources & Applications Facility (BRAF) at C-DAC Pune, funded by the National Supercomputing Mission, Government of India. Experimental data: EMPIAR-10988 and the CryoET Data Portal.
