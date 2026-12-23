# Real-data validation on a SLURM GPU cluster

These scripts reproduce the experimental part of the manuscript (Sections 3.4–3.6, Table 3, Fig. 8). They were run on the BRAF cluster at C-DAC Pune (partition `braf`, NVIDIA V100 GPUs); adjust the `#SBATCH` lines for another cluster.

Data: *S. pombe* lamella tomograms from EMPIAR-10988, distributed by the CryoET Data Portal as datasets 10000 (defocus) and 10001 (Volta phase plate), with the Portal's ground-truth cytosolic-ribosome annotations. Template: EMD-14418.

## Steps

1. **Environment (login node, once).** `bash cdac/00_setup_login.sh` creates a conda environment with GeoFilter-ET, `awscli`, `cryoet-data-portal` and pytom-match-pick 0.9.0 (Python 3.10), and runs the unit tests.
2. **Data (login node).** `python cdac/01b_portal_crop.py --datasets 10000 10001 --runs <RUN ...> --download`
   reads each tomogram's OME-Zarr copy chunk by chunk (resumable), keeps the 512 × 512 window with the most annotated ribosomes and the ribosome z-range ± 20 slices, and writes `<RUN>_crop.mrc`, the tilt angles, the cropped annotations and `tomos.txt` / `truth.txt`.
   Development runs: 10000-TS_027, 10001-TS_0006. Test runs: 10000-TS_030, 10000-TS_043, 10001-TS_0008, 10001-TS_0009.
3. **Checks.** `python cdac/check_contrast.py` (ribosomes are darker than background in both datasets, so the template is inverted). The tilt axis lies along y (`AXIS=90`).
4. **Template and mask (CPU).** `python cdac/make_template.py` resamples EMD-14418 to 13.48 Å by Fourier cropping, centres it, inverts the contrast and writes a 40³ box with a soft 165 Å spherical mask.
5. **Filtering (CPU).** `sbatch cdac/02_filter.sbatch` filters every tomogram in `tomos.txt`: Gaussian, radial, geometry and wrong-axis deconvolution over the parameter grid, in 256³ tiles. The CTF and dose options are set per dataset inside the script (10000: `--ctf flip --defocus 4 --dose 3.05`; 10001: `--ctf none --dose 2.39`). Output files are named `<RUN>__<version>.mrc`.
6. **Template matching (GPU).** List the filtered files in `tm_list.txt`, then `sbatch cdac/03b_tm_loop.sbatch`. It runs `cdac/tm_one.sh` for each file (pytom-match-pick, per-tilt weighting, particle diameter 300 Å, 2 × the annotated count of candidates, match radius 9 voxels) and writes `scores/<RUN>__<version>.json` with AP and best F1. Finished files are skipped, so the job can be resubmitted.
7. **Selection and test.** Choose each filter's setting by mean AP over the two development runs, record it, then filter and score the test runs with only those settings. `python cdac/05_summarise.py` collects the scores.

## Disk and time

Each filtered sub-volume is about 0.1–0.3 GB; delete pytom's score and angle maps after scoring (`tm_one.sh` does this). One template-matching run takes about 17 min on one V100. Keep data in scratch space, which may be purged after a fixed period: copy results off when finished.
