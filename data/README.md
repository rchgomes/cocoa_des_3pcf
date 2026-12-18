# Table of contents

1. [Input files and their sources](#inputs)
    1. [Downloading the inputs](#downloading_inputs)
    2. [The released covariance and simulations](#released_covariance)
2. [The ASCII likelihood inputs](#ascii)
3. [Generated calculations](#generated)
4. [Demonstration source processing](#sources)
5. [Acknowledgements](#acknowledgements)

# Input files and their sources <a name="inputs"></a>

The project includes these inputs in version control (the FITS and NPZ
files through Git LFS), so nothing needs to be downloaded before running
the examples. Every input names its origin:

| Input | Origin and pinned revision | Paper |
|---|---|---|
| `upstream_y3/`: simulated DES Y3 $`\xi_\pm`$ and Map3 vectors at the CosmoGrid cosmology, the 796-mock joint covariance and nine CosmoSIS configurations | [3pcf_integrator](https://github.com/rchgomes/3pcf_integrator) at commit `d6098d326dcb03bc750adcc9627119f52d928944`; manifest [y3_reference_manifest.yaml](y3_reference_manifest.yaml) | [Methods paper](https://arxiv.org/abs/2503.03964); simulations from [CosmoGrid](https://arxiv.org/abs/2209.04662) |
| `upstream_y3_observed/`: observed unblinded DES Y3 $`\xi_\pm`$ and Map3 vectors, the same covariance, nine configurations and the published 16-mode MOPED matrix of the cut $`\xi`$ rows | Same repository and commit; manifest [y3_observed_manifest.yaml](y3_observed_manifest.yaml) | [DES Y3 third-order shear results](https://arxiv.org/abs/2508.14018) |
| `upstream_healpix/pixel_window_n1024.fits`: scalar HEALPix pixel window at NSIDE 1024 | [healpy-data](https://github.com/healpy/healpy-data) at the commit and URL in [pixel_window_manifest.yaml](pixel_window_manifest.yaml) | [HEALPix, Górski et al. 2005](https://arxiv.org/abs/astro-ph/0409513) |
| `upstream_cosmosis/des-y3-scale-cuts.ini`: the DES Y3 cosmic-shear $`\xi_\pm`$ scale cuts, the source of `des_y3_xi_scale_cut.mask` | [cosmosis-standard-library](https://github.com/cosmosis-developers/cosmosis-standard-library/blob/a1dfcdac225ab184fa0acefed88064887a9ef07c/examples/des-y3-scale-cuts.ini) at commit a1dfcda (SHA-256 92b5f050…6a14) | [DES Y3 cosmic shear, Secco et al. 2022](https://arxiv.org/abs/2105.13544) |
| `demonstration/`: the processed source distribution (`y3_demo_sources.fits`) and its processing record (`y3_demo_sources.yaml`) | Produced in this project from the `upstream_y3/` inputs ([demonstration source processing](#sources)) | |
| `chains/rafael/datavector_2pt3pt/` (local, never committed): 400 measured joint $`\xi_\pm`$/Map3 vectors and their FITS files | Supplied by the author of the DES Y3 measurement ([acknowledgements](#acknowledgements)) on the group's server; manifest [rafael_datavector_2pt3pt.sha256](rafael_datavector_2pt3pt.sha256); downloaded by [scripts/download_rafael_sims.sh](../scripts/download_rafael_sims.sh) | [Methods paper](https://arxiv.org/abs/2503.03964); [CosmoGrid](https://arxiv.org/abs/2209.04662) |
| `chains/rafael/maps_cov_512_v2/` (local, never committed): CosmoGrid DES Y3 shear maps at NSIDE 512 with repeated noise realizations | Supplied by the same author on the group's server; manifest [rafael_maps_cov_512_v2.sha256](rafael_maps_cov_512_v2.sha256); downloaded by the same script and described in the [map guide](../notes/covariance_from_simulations/MAPS_README.md) | [Methods paper](https://arxiv.org/abs/2503.03964); [CosmoGrid](https://arxiv.org/abs/2209.04662) |

The manifests record the source commit, the Git blob hash and the byte
length of every copied file, and the upstream INI files document the
source analysis; they are not scripts that this project executes.

## Downloading the inputs <a name="downloading_inputs"></a>

[scripts/download_y3_data.sh](../scripts/download_y3_data.sh) names all
24 DES Y3 files: it downloads each from the pinned commit and checks its
hash against the manifests. A present file with the right hash is left
alone; a mismatching file stops the script and is never overwritten.
[scripts/convert_desy3_fits.py](../scripts/convert_desy3_fits.py) is the
bridge from these FITS sources to the likelihood: it writes the ASCII
inputs the `.dataset` files name
([the ASCII likelihood inputs](#ascii)) and leaves the upstream files
unchanged.

**Step :one:**: to recreate or verify the DES Y3 inputs (11.7 MB in
total), run from `projects/des_3pcf`:

```bash
bash scripts/download_y3_data.sh
```

An optional directory argument
(`bash scripts/download_y3_data.sh /some/dir`) downloads the set
somewhere else for inspection.

**Step :two:**: the two simulation products of the last two table rows
download separately, because of their size, into the ignored
`chains/rafael/`. From
`projects/des_3pcf`, choose `datavector_2pt3pt` (800 files, 21 MB),
`maps_cov_512_v2` (15,999 files, 378 GB) or `all`:

```bash
bash scripts/download_rafael_sims.sh datavector_2pt3pt
```

The script checks every file against the committed manifests named in the
table and keeps it only when its SHA-256 matches, so an interrupted
download can be restarted.

## The released covariance and simulations <a name="released_covariance"></a>

The released joint covariance in `upstream_y3/` came from these
simulations. Every covariance there used 796 mocks, the four cutouts of
each of 199 CosmoGrid skies (confirmed by the measurement's author).
Three COVMAT headers disagree and are typos; the files are kept as
released, and 796 is the count to use:

- `NSIM=500` in `xip_xim_map3_covariance_8ARCMINCUT_25Feb25.fits`
- `NSIM=500` in `real_map3_desy3_unblind_scalecut3pcf_796simcov_2025Mar11.fits`
- `NSIM=400` in `sim_map3_emu-NLA-cosmoCosmogrid-24FEBRUARY2025_WITH_COV.fits`

The Map3-only matrix is a block of the joint xi/Map3 one, but the
standalone two-point covariance differs from the joint file's two-point
block. Use the joint reference consistently; do not splice the two
products together. The scripts that produced the released measurements
are stored at NERSC.

The `datavector_2pt3pt` download holds the NSIDE 1024 paper-estimator
measurements: 400 matched NPY/FITS pairs, the four independent DES
cutouts of each of 100 fiducial CosmoGrid simulations. Each `.npy`
holds one joint vector in the released data-vector row order (200
xi-plus, 200 xi-minus and 80 Map3 entries), its `.fits` carries all bin
and scale information, and the NPY ordering agrees exactly with the
FITS columns. The paper covariance used 199 simulations; the
measurement's author retains only these first 400 vectors.

The released simulated vectors and the observed measurements are
different scientific inputs. They belong in `data/`; predictions saved
to detect a change in the calculation belong in `tests/`.

Neither input establishes that this port matches the published
estimator, cuts or likelihood. See
[the six cases](../README.md#examples) for the examples' choices and
[the paper comparison](../README.md#estimator) for the remaining
differences. The full simulation realizations are not included, and the
released covariance does not replace the simulations needed to
calibrate a covariance correction.

# The ASCII likelihood inputs <a name="ascii"></a>

The likelihood reads only plain-text files in `data/`, in the lsst_y1
formats; it never opens a FITS file.
[scripts/convert_desy3_fits.py](../scripts/convert_desy3_fits.py) writes
the measured inputs: the measurements and the covariance from the released
FITS files above, the scale-cut mask from the CosmoSIS INI file, and the
source n(z) from `demonstration/y3_demo_sources.fits`. The two synthetic
vectors are model predictions, written by
`scripts/make_synthetic_datavectors.py`
([demonstration source processing](#sources)).

| ASCII input | Format (one line per entry) | Contents |
|---|---|---|
| `des_y3_real.datavector` | `index value` | The observed (unblinded) joint vector: 400 $`\xi_\pm`$ rows, then 80 Map3 rows |
| `des_y3_sim.datavector` | `index value` | The released simulated joint vector at the CosmoGrid cosmology |
| `des_y3_nla_synthetic.datavector` | `index value` | This project's fixed synthetic NLA fiducial mean |
| `des_y3_tatt_synthetic.datavector` | `index value` | The matching synthetic TATT fiducial mean |
| `des_y3_joint.cov` | `i j value` (upper triangle) | The 796-simulation joint covariance |
| `des_y3_xi_scale_cut.mask` | `index value` (0 or 1) | The DES Y3 cosmic-shear scale cuts: 227 of 400 $`\xi`$ rows and all 80 Map3 rows kept; read by `des_y3_joint1.dataset` and `des_y3_joint6.dataset` |
| `des_y3_xi_only.mask` | `index value` (0 or 1) | All 400 $`\xi`$ rows kept and every Map3 row cut, for power-only feedback |
| `des_y3_source.nz` | `z n1 n2 n3 n4` | The processed source distributions; each line is one histogram cell of width `nz_source_bin_width = 0.01` centred on `z` |

The compression of cases 1 and 6 is not an ASCII table: `des_y3_moped_compression.npz`
(the format of `likelihood/compression.py`, as for case 5) holds the matrix,
the row labels the likelihood checks and the provenance. The script builds it
from the published MOPED file
`upstream_y3_observed/data/moped/moped-moped-compress-2pt.txt` (plain text,
one row per kept $`\xi`$ row and one column per mode): its 16 modes replace
the 227 cut $`\xi`$ rows, and the 80 Map3 rows pass unchanged. The
published matrix was trained on the analytic DES Y3 covariance, not on
the 796 simulations.

The ASCII files store no row geometry. Each `.dataset` file states it
with lsst_y1's key names (`source_ntomo`, `n_theta`, `theta_min_arcmin`,
`theta_max_arcmin`) plus `map3_radii_arcmin`, and the likelihood rebuilds
the rows from those keys. The Map3 side bins are stated in
[likelihood/joint_shear.yaml](../likelihood/joint_shear.yaml)
(`sas_theta_min_arcmin`, `sas_theta_max_arcmin`, `sas_ntheta`,
`sas_theta_lower_cut_arcmin`). Before writing anything, the converter
checks that the FITS rows equal the rows rebuilt from the keys, and
[tests/test_y3_scale_cut_mask.py](../tests/test_y3_scale_cut_mask.py)
rebuilds the scale-cut mask from `upstream_cosmosis/des-y3-scale-cuts.ini`.

The committed ASCII files already match the committed FITS files, so the
examples run without any conversion step.

**Step :one:**: to rewrite the ASCII inputs after an upstream FITS file
changes (a few seconds), run from `projects/des_3pcf`:

```bash
python scripts/convert_desy3_fits.py
```

# Generated calculations <a name="generated"></a>

No preparation command exists: the Cobaya model computes CAMB and the
matter bispectrum at each evaluation, so there is no saved theory table
to create first. Generated products are written under the project's
ignored `chains/` directory by the notebooks that explain them.

| Generated file | How to create it |
|---|---|
| `chains/independent_pilot_compression.npz` | Run [EXAMPLE_COMPRESSION.ipynb](../EXAMPLE_COMPRESSION.ipynb) including its direct TATT derivative calculation; the case-5 dataset `des_y3_joint5_sim.dataset` reads this matrix |
| `chains/conditional_xi_compression.npz` | Run the conditional-xi section of [EXAMPLE_COMPRESSION.ipynb](../EXAMPLE_COMPRESSION.ipynb) |
| `chains/joint_feedback/` | Run [EXAMPLE_JOINT_FEEDBACK.ipynb](../EXAMPLE_JOINT_FEEDBACK.ipynb) |
| `chains/EXAMPLE_EVALUATE3_fisher.npz` | Run the Fisher section of [EXAMPLE_EVALUATE3.ipynb](../EXAMPLE_EVALUATE3.ipynb) |

One generated input is tracked in `data/`, because the datasets of
cases 2, 3 and 4 name it:

| Tracked file | How to create it |
|---|---|
| `des_y3_lensing_counterterms.json` | `python projects/des_3pcf/scripts/make_lensing_counterterms.py --example EXAMPLE_EVALUATE3.yaml --cutoff 1.0 --chi-star 600.0 --tolerance 0.05 --output data/des_y3_lensing_counterterms.json` |

It holds the six [lensing-counterterm](../README.md#lensing_counterterms)
templates of the Map3 rows, the cutoff, the row cut, the transform
settings they were computed with, and the fiducial point. The likelihood
reads it only with `lensing_counterterms: true`.

The compression matrix is trained from the chosen derivatives using an
independent teaching covariance; it is not the published compression.
Generated calculations stay in `chains/`; stored reference values for
numerical comparisons, including timing vectors, stay in `tests/`.
Sampler chains use their configured chain directory.

# Demonstration source processing <a name="sources"></a>

The included `demonstration/y3_demo_sources.fits` is produced from the
`NZ_SOURCE` extension of
`upstream_y3/data/dv/sim_2pt-NLA-cosmoCosmogrid-04Nov24.fits`: it clips
negative samples and renormalizes each source bin. Its YAML record
contains the input and output hashes and the amount removed. The clipping
is a teaching assumption of this project, not a recalibration of the DES
source model. Recorded absolute paths describe where the processing
occurred; consumers resolve the included file from their YAML
configuration and check its hash.

Reproduce the processing in the source-distribution section of
[EXAMPLE_EVALUATE3.ipynb](../EXAMPLE_EVALUATE3.ipynb). After its setup cell,
you can jump directly to that section without running a cosmology or Fisher
calculation. It shows clipping, the removed area and normalization, and
checks that the resulting samples exactly match the included file;
`tests/test_prepare_demo_sources.py` executes those same cells.
An optional cell writes a FITS copy under `chains/`; it never replaces the
input in `data/`. Changing the source model of an inference requires changing
`nz_source_file` in its `.dataset` file explicitly.

The synthetic vectors `des_y3_nla_synthetic.datavector` and
`des_y3_tatt_synthetic.datavector`, which the `_sim` datasets read, are
this project's own: the model's mean at the fiducial point of
`EXAMPLE_EVALUATE3.yaml` (NLA) and `EXAMPLE_EVALUATE4.yaml` (TATT).
`python scripts/make_synthetic_datavectors.py` writes them; rerun it after
any change to the theory, the row geometry or the likelihood defaults.
`tests/test_synthetic_datavectors.py` fails when they are out of date
([the ASCII likelihood inputs](#ascii)).

# Acknowledgements <a name="acknowledgements"></a>

**We thank Rafael C. H. Gomes for making the analysis inputs available
through [3pcf_integrator](https://github.com/rchgomes/3pcf_integrator).**
The released files retain their original names and contents.

The observed vectors are the Dark Energy Survey collaboration's Y3
measurement, built on its Y3 shape catalogue; credit the collaboration
and cite the [third-order shear results](https://arxiv.org/abs/2508.14018)
when using them. The simulated vectors, the 796-mock covariance, the measured
simulation vectors and the local shear maps come from CosmoGrid-based
DES Y3 simulations
([Kacprzak et al.](https://arxiv.org/abs/2209.04662)). The pixel window
is the official HEALPix table distributed with healpy
([Górski et al. 2005](https://arxiv.org/abs/astro-ph/0409513)).
