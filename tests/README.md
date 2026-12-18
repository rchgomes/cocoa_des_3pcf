# Physical and numerical checks

The tests are organized by the quantity being checked.

- [Data-vector checks](data_vector/README.md) cover the physical bispectra,
  angular transforms, interpolation and both aperture routes.
- [Covariance checks](covariance/README.md) cover halo preparation, joint
  cumulant terms, xi spin and noise factors, shared geometry and the
  production covariance driver.
- [Likelihood, forecast and driver checks](#python_cli) cover the Cobaya
  likelihood, the forecast arithmetic and the project drivers. Their files
  sit directly in `tests/`.
- [Map-generation checks](#gptg) under `gptg_pilot/` exercise the
  simulated-map scripts on small arrays and run with the routine tests.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  measure angular orders, interpolation and source choices, derivative
  steps, feedback responses and estimator conventions, with saved records
  in `studies/results/`. Run them separately from the routine tests.
- The [validation record](VALIDATION.md) holds the dated executed totals
  in each build mode, the environment they ran in, and the command flow
  that reproduces them.
- Two slower numerical checks have their own sections in the data-vector
  guide: the
  [matter-spectrum emulator accuracy test](data_vector/README.md#matter-spectrum-emulator-accuracy-test),
  which refuses the saved reference until it is
  [regenerated](data_vector/README.md#fisher_reference_regeneration)
  at the examples' physics, and
  [FoM convergence](data_vector/README.md#fom-convergence), which gives
  the candidate Fisher setting from a `--ladder` run and a quick screen:
  the example settings as an MCMC runs them, then four settings,
  passing when each of the three estimated Fisher figures of merit
  changes by less than 1% between the last two.

Most checks assert exact conditions: analytic or pinned references,
refusals with named diagnostics, and bitwise restoration of a revisited
state. Numerical-accuracy checks are scored with the prediction
difference

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d,
```

where $`\delta d`$ is the tested prediction minus the reference
prediction and $`C`$ is the measurement covariance. Numerical settings
pass when $`\Delta\chi^2 < 0.2`$ at every tested point; the
hybrid-emulator comparison is advisory and reports its distances without
a pass limit. On a failure, read the sector guide for the failing file
before touching any saved reference: do not regenerate a reference to
silence an unexplained failure.

1. [Running the checks](#running)
2. [Likelihood, forecast and driver checks](#python_cli)
3. [Map-generation checks](#gptg)
4. [Build modes](#modes)
5. [What passing establishes](#scope)
6. [Matter-emulator support](#matter_emulator_support)
7. [Cold-matter substitution error](#cold_total)

## Running the checks <a name="running"></a>

The commands assume Cocoa is active, the component library has been built
using the [project instructions](../README.md#build), and the current
directory is `Cocoa/`. Most tests create small arrays without DES data
products or a Boltzmann solve. A few build the actual Cobaya model of a
numbered example, so they run CAMB at one point. The BACCO component
checks also use the installed paired emulator and weights; they do not
download them or run a survey forecast.

**Step :one:**: reserve parallel work for OpenMP and keep BLAS serial.

Linux:

```bash
export OMP_NUM_THREADS=4
export OMP_THREAD_LIMIT=4
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
```

macOS:

```bash
export OMP_NUM_THREADS=4
export OMP_THREAD_LIMIT=4
export OMP_PROC_BIND=disabled
export OMP_PLACES=cores
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
```

Set these variables before starting Python. The checks normally request
one OpenMP worker; the thread comparisons use one, two, three and four
workers and require the same float64 bits from every worker count, so no
output depends on which worker computed it. BLAS remains at one thread
throughout, including in child processes. Run one test process at a
time; additional test processes would each have their own thread team.

**Step :two:**: run the small physical, numerical and driver checks.

```bash
python -m pytest -q projects/des_3pcf/tests
```

Pytest lists passed, failed and skipped checks at the end. A skipped
comparison has not been validated. To run one test file or folder,
replace the directory in the command with its path from the tables
below. The covariance references are analytic formulas or independently
organized contractions; the aperture reference includes the hash of its
pinned external source.

## Likelihood, forecast and driver checks <a name="python_cli"></a>

The Python files directly in `tests/` check the Cobaya likelihood, the
forecast arithmetic and the project drivers. Most run on small arrays the
tests build; the likelihood group, the checks on the Cobaya model of an
example and the timing functional check build the actual Cobaya model of
a numbered example, so they run CAMB. Each table row is one test file.

Shared inputs and helpers live in
[`cocoa_test_utils.py`](cocoa_test_utils.py), the project's test harness,
which holds no test of its own: a test file loads it by path under the
module name `des_3pcf_cocoa_test_utils` and binds it to `u`, and no test
file imports another test file. The focused input modules beside it
(`toy_inputs.py`, `theory_inputs.py`, `native_inputs.py`,
`likelihood_example.py`) stay separate files, imported by name, and
`conftest.py` owns the import paths; none contains a test.
`refusal_worker.py` runs one deliberately invalid call in a separate
Python process, so the required diagnostic and exit status are observed
rather than assumed; it also runs the supplied-bispectrum refusal cases
of `test_supplied_baseline.py` (`refusal_worker.py supplied <case>`).

### Input and configuration contracts <a name="python_cli_inputs"></a>

| File | Mechanism |
|---|---|
| `test_input_contracts.py` | Stop invalid scientific inputs with a named diagnostic before any calculation. |
| `test_bacco_configuration.py` | Refuse invalid BACCO targets before a forecast or sampler starts. |

### Likelihood on the Cobaya route <a name="python_cli_likelihood"></a>

| File | Mechanism |
|---|---|
| `test_joint_input_checks.py` | Check the per-row multiplicative shear calibration, and that revisiting a parameter point restores the prediction bit for bit. |
| `test_bfmt_suppression.py` | Pin the likelihood's power-response read against an independent interpolation and check the end-to-end wiring of the power-only feedback key. |
| `test_bacco_cobaya.py` | The same power-response pinning for the paired BACCO responses, with the installed neural networks. |
| `test_notebook_wrappers.py` | Check that the interface wrappers hold exactly the likelihood's joint vector and follow parameter changes. |
| `test_velocity_shear.py` | The velocity-shear terms of the xi rows on analytic tables: the four one-loop spectra against FAST-PT values for the same linear power (`reference_velocity_shear_fastpt.json`), the projection against a Limber integral written in the test with the physical signs, the exact dependence on each amplitude, cache rebuild and bitwise restoration when the linear power changes, equal bits for one to four threads, and refusals. On the Cobaya model of case 4 with `DES_CT_1` sampled: the xi rows are quadratic in it, the Map3 rows linear, and at 0 the xi rows equal the transform of the core's own spectra bit for bit. |
| `test_ia_convention.py` | One amplitude convention for both statistics (it pins the Map3 vertex weights of the core's `ia_coefficients`), on the Cobaya model of case 4 with `DES_CT_1 = 2.5` sampled: the Map3 model's second-order IA bispectra (density-density-E, density-E-E and E-E-E), evaluated with the likelihood's IA record on twelve triangles, against the tree-level expressions of Gomes et al. (arXiv:2601.09133; Eqs. 51, 52, 56 and 62 to 64) typed in the test at the sampled amplitudes; and the xi rows, bit for bit, against the transform of the core's spectra plus the velocity-shear spectra at the sampled `DES_CT_1`. |
| `test_lensing_counterterms.py` | The lensing counterterms of the Map3 rows. On analytic tables, with a stand-in for the transform plan that stores the Legendre coefficients it receives: the kernel constants against a quadrature of n(z)/chi(z), the per-row algebra with shear calibration, the coefficients of the IR, UV and full integrals against integrals written in the test, the six templates against their closed form for a power-law table (with the template distance limit out of reach, always reached, and reached inside the multipole grid), the covariance term of the analytic marginalization, and refusals. On the Cobaya model of case 3 with the option on: the Map3 rows are linear in the sampled amplitudes with the template rows of the shipped file as slopes, the kept rows stay within 8 percent of the standard Map3 rows, a row the file cuts no longer changes the likelihood, the marginalized log-likelihood equals a Gaussian with the stated covariance term computed with NumPy, and an amplitude away from 1 together with the analytic prior stops the run. |
| `test_nautilus_examples.py` | Run the shared Nautilus driver on an analytic posterior and check that every prior enters the posterior exactly once. |

Theory tables and the background come from one evaluation of one Cobaya
model, so the supplied bispectrum table and the background always share
their redshifts and $`\Omega_{\rm m}(z)`$; no separate cross-file check
is needed.

### Sources and survey rows <a name="python_cli_sources"></a>

| File | Mechanism |
|---|---|
| `test_prepare_demo_sources.py` | Execute the actual source-preprocessing notebook cells: clip negative n(z) samples to zero, renormalize each curve, and compare hand-integrated areas. |
| `test_source_grids.py` | Source reconstruction, source sampling and power-table sampling on controlled positive densities. |
| `test_survey.py` | Survey labels, angular units, ASCII inputs and quadrature on small arrays; unequal radii and unsorted source labels must keep their association through the readers. |
| `test_estimator_geometry.py` | Keep radial binning, representative sides and triangle cuts distinct, against an explicit retained-triangle sum independent of the transform. |
| `test_core_two_point_sequences.py` | Restore the DES Y3 two-point bridge after raw notebook calls, compared with independently initialized processes. |

### Forecast arithmetic <a name="python_cli_forecast"></a>

| File | Mechanism |
|---|---|
| `test_forecast.py` | Derivatives and joint parameter information on polynomial and two-dimensional Gaussian examples. |
| `test_forecast.py` | Information accounting with deliberately large correlated two/three-point fluctuations, independent of any survey prediction. |
| `test_fisher_notebook.py` | The notebook's fixed-dark-energy calculation ($`w_0`$ and $`w_a`$ held at their fiducial values), with intrinsic alignments still varied. |
| `test_derivative_templates.py` | Covariance-weighted degeneracy from derivative templates, without a physical model call. |
| `test_finite_sign_pair.py` | Finite model distances with independent Gaussian innovations. |
| `test_compression.py` | Local Fisher preservation under compression and the finite-mock sampling prescription. |
| `test_compression.py` | Print and check the covariance factors of the [project README's table](../README.md): the Hartlap, Dodelson–Schneider and Percival values at the quoted precision, the Percival exponent against the compiled likelihood, and the Percival factor as the posterior variance by direct integration on a linear toy. |
| `test_inference.py` | Statistical selection, prior accounting and example configuration on a small explicit linear mean. |
| `test_compression.py` | The known-component precision examples, with noncommuting covariances separating the ordered cross products. |
| `test_precision_notebook.py` | The covariance teaching example and the external simulation identities. |
| `test_fisher_notebook.py` | The derived forecasts of the actual intrinsic-alignment notebook cells, without a physical mean. |
| `test_fisher_notebook.py` | Bounded tests of numbered inputs and the native intrinsic-alignment response they exercise. |
| `test_fisher_notebook.py` | The direct Cobaya notebook path, which must use the same likelihood prediction as the numbered examples. |
| `test_forecast.py` | The thin adapters and the stated limits of the shared accuracy diagnostic, on small polynomial and matrix examples. |

### Study arithmetic and reuse <a name="python_cli_studies"></a>

| File | Mechanism |
|---|---|
| `test_accuracy_controls.py` | Count refinement separately from the physical convergence tests: exact half/quarter/double-step stencil reuse, QR/SVD nuisance projection, weak directions and joint observable-block substitutions. |
| `test_full_smaller_step_study.py` | The quarter-step cells of the Fisher accuracy notebook, with polynomial means supplying exact derivatives. |
| `test_coupling_high_orders.py` | The geometric coupling against independent quadrature at the larger study orders. |

The scientific calculations behind these are visible in
`EXAMPLE_FISHER_ACCURACY.ipynb`.

### Model state and the core bridge <a name="python_cli_bridge"></a>

| File | Mechanism |
|---|---|
| `test_bridge_cache.py` | Changing the intrinsic-alignment or feedback amplitudes, which belong to one query, must give a new prediction without rebuilding the model's power, background, source and bispectrum tables; physical scalar or table changes must rebuild them. |
| `test_background_fraction.py` | Which expansion history the matter fit and halo covariance use (the pressureless $`H(z)`$ identity or an explicit provider table), and that an earlier model keeps its own fraction. |
| `test_supplied_baseline.py` | Replace the absolute matter bispectrum B with analytic tables: check off-grid values, that the tree-level, power and intrinsic-alignment pieces stay unchanged, and that each covariance family scales with the supplied B. |
| `test_shared_variance.py` | Shared smoothing through the project adapter on a controlled spectrum: state ownership, input selection and the numerical controls. |
| `test_bridge_background_analytic.py` | The bridge's distance derivative against the analytic geometry $`\chi = Lz/(1+qz)`$, and its effect on the intrinsic-alignment projection. |
| `test_bridge_sizes.py` | Refuse table counts whose product overflows a C int before any array is read. |
| `test_bridge_sizes.py` | A reset forgets the source-bin count of the old n(z) table. |
| `test_nz_table_bin_count.py` | The n(z) readers refuse a table whose bin count differs from the declared one. |

### Joint data and inputs <a name="python_cli_joint_data"></a>

| File | Mechanism |
|---|---|
| `test_joint_input_checks.py` | Load dataset A, then a dataset B differing in size, selected rows, compression and mock count, then A again: the result must match a fresh interpreter's A bit for bit, and a refused dataset must leave no dataset. |
| `test_joint_input_checks.py` | Refuse a covariance whose two triangles disagree, judged in correlation units so a small Map3 block is checked on its own scale, and a compression trained on the same simulations as the finite-simulation covariance. |
| `test_input_contracts.py` | The integer types of the two routes of `xi_from_power`: the notebook route converts any integer width after a range check, the production route requires int32. |
| `test_y3_scale_cut_mask.py` | Rebuild `data/des_y3_xi_scale_cut.mask` from the DES Y3 cosmic-shear scale cuts of the CosmoSIS standard library and the released rows (227 xi rows kept, every Map3 row kept). |
| `test_forecast.py` | Shared `cosmolike_notebook_utils` functions: `stable_inverse` keeps the constrained directions when a parameter carries no information, `cache_record` keeps the checksum of every input when two share a file name, and `get_FoM` refuses a Fisher matrix that is not positive definite. |

### Checks on the Cobaya model of an example <a name="python_cli_examples"></a>

| File | Mechanism |
|---|---|
| `test_synthetic_datavectors.py` | Evaluate cases 3 (NLA) and 4 (TATT) at their fiducial points; the synthetic data vectors are the model's mean there, so $`\chi^2`$ must vanish. |
| `test_estimator_geometry.py` | Evaluate `EXAMPLE_EVALUATE3.yaml` once per cutoff: the default opening-angle cutoff `map_mmax: 20` must reproduce the vector at the published measurement's cutoff 100 within its bounds, and the Legendre cutoff `map_lmax: 20` must stay within the bounds of 50. |

A nonzero $`\chi^2`$ in the synthetic-vector check means the vectors are
out of date and `scripts/make_synthetic_datavectors.py` must be rerun.

### Timing controls <a name="python_cli_timing"></a>

| File | Mechanism |
|---|---|
| `test_benchmark_scaling.py` | Run the real timing driver ([the timing guide](timing/README.md)) on two points at one and two threads: component accounting, recomputation guards and cross-thread agreement. |
| `test_scaling_plot.py` | The timing display with controlled numbers, never measured runtimes. |
| `test_quadrature.py` | Fixed quadrature measures, fine rules and oscillating integrals. |

## Map-generation checks <a name="gptg"></a>

The test files under `gptg_pilot/` check the simulated-map generation and
measurement scripts of `scripts/` on small arrays and file trees, and the
routine pytest command collects them with the rest. They import each
script and call its functions directly; no sky map is generated and no
TreeCorr measurement runs. The saved precision, timing and completeness
evidence of the pilot ensemble is described in the
[maps guide](../notes/covariance_from_simulations/MAPS_README.md).

| File | Mechanism |
|---|---|
| `test_map_dispatch.py` | The measurement coordinator of `scripts/measure_full_joint_mpi.py`, driven by fake MPI messages: whole-map ownership, resume from per-task checkpoints, refusal of legacy checkpoints, and shard merging. |
| `test_generation_dispatch.py` | One-process and coordinator map generation of `scripts/generate_ensemble_mpi.py` without computing sky maps: per-map global seeds, resume from the journal, and identical one- and two-rank journals. |
| `test_generation_dispatch.py` | The refined RING geometry and ensemble validation groups of `scripts/generate_maps.py` and `scripts/verify_ensemble.py`: exact NESTED parent/child refinement, refused resolutions and noise scaling. |
| `test_map3_polarization.py` | The shared-pixel Map3 polarization identity of `scripts/measure_full_joint_mpi.py` on tiny spherical catalogues, against direct triangle sums. |

`check_analysis_pipeline.py` in the same folder is a standalone check,
not a pytest file: it executes the covariance-algebra cells of the
companion notebook
`notes/gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb` on controlled
inputs.

**Step :one:**: run the standalone notebook-algebra check.

```bash
python projects/des_3pcf/tests/gptg_pilot/check_analysis_pipeline.py
```

## Build modes <a name="modes"></a>

The default build retains strict floating-point arithmetic. Debug mode
uses the project Makefile's diagnostic flags. Rebuild after changing the
mode so that object files do not retain flags from the earlier build.

**Step :one:**: build the debug mode.

```bash
COSMOLIKE_DEBUG_MODE=1 make -C projects/des_3pcf/interface -f MakefileCosmolike -j1
```

**Step :two:**: run the same checks.

```bash
python -m pytest -q projects/des_3pcf/tests
```

**Step :three:**: restore the default build.

```bash
make -C projects/des_3pcf/interface -f MakefileCosmolike -j1
```

The Makefile keeps separate strict and debug object directories and
relinks the mode you select. Thread comparisons retain the same input
arrays and ordered sums. There is no timing loop in the routine tests;
timing runs are the separate quiet-machine exercise of
[the timing guide](timing/README.md).

## What passing establishes <a name="scope"></a>

Passing establishes agreement for the tested component inputs, including
complex signs, repeated field labels, output layout and memory the caller
allocates and keeps. Independent references include the physical TATT
components and angular transforms as well as the covariance terms. The
checks do not establish a finite-catalogue covariance, Y3/Y6 publication
reproduction or survey Fisher accuracy; those require the inputs and
refinements of the whole estimator. Whether shared smoothing may replace
the local variance reference is decided by the full-forecast acceptance
record in
[studies/shared_variance_validation.md](studies/shared_variance_validation.md).

## Matter-emulator support <a name="matter_emulator_support"></a>

[check_matter_emulator_support.py](check_matter_emulator_support.py) asks
the candidate Cobaya provider for the two matter fields required by this
project: total matter (`delta_tot`) and cold matter (`delta_nonu`,
baryons plus cold dark matter), at fixed neutrino mass 0.06 eV. This
small check precedes any random-cosmology accuracy comparison, because
replacing cold matter by total matter would change the physical model.

**Step :one:**: select the candidate code checkout.

```bash
export EMULATOR_CODE_DIR=/path/to/emulators_code
```

**Step :two:**: select its model-data checkout.

```bash
export EMULATOR_DATA_DIR=/path/to/emulators_data_lcdm
```

**Step :three:**: run from activated Cocoa, with one thread for each
numerical library.

```bash
python projects/des_3pcf/tests/check_matter_emulator_support.py
```

The result is written to `chains/matter_emulator_prior/support.txt`; exit
status 1 reports a missing required field. The check enables
`cold_power: eisenstein_hu` with the project's number of massive species
and verifies the linear-field interface at fixed mass in flat LCDM. It
does not establish the approximation's accuracy or supply nonlinear cold
power.

## Cold-matter substitution error <a name="cold_total"></a>

`compare_cold_total_power.py` isolates the error of using total power
where the likelihood requests linear cold power. Both runs use CAMB,
retain the actual neutrino density and all other model choices, and keep
the measurement covariance fixed. Each command starts a fresh process, so
a cached native table cannot conceal a changed spectrum. The three points
are the first example's fiducial and two changes of $`\Omega_m`$ to 0.25
and 0.40, all at neutrino mass 0.06 eV; the other fiducial parameters
stay fixed.

The reported distance is the usual
$`\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d`$: the prediction
difference contracted with the covariance inverse, not the difference
between two fits to the observed data. For a finite-simulation likelihood
it remains a Gaussian covariance-distance diagnostic, not a change in
that log-likelihood.

**Step :one:**: run from activated Cocoa with the true cold spectrum.

```bash
python projects/des_3pcf/tests/compare_cold_total_power.py --mode exact --output projects/des_3pcf/chains/cold_total_mnu006
```

**Step :two:**: replace only cold power with total power.

```bash
python projects/des_3pcf/tests/compare_cold_total_power.py --mode total --output projects/des_3pcf/chains/cold_total_mnu006
```

The saved vectors, total-to-cold power-ratio tables, distances,
configuration and native/source revisions land under `chains/`. The first
example is the NLA, fixed-covariance case with its native mask and MOPED
transformation: the cold table is handed to the core, but the active
shear/Map3 mean does not depend on the halo variance that consumes it, so
a small distance here does not validate substituting total power in a
halo covariance or in another observable that actively uses the cold
field.
