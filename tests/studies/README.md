# Optional studies

## :interrobang: FAQ: What are optional studies? <a name="optional_studies"></a>

Optional studies explore how numerical settings and modeling choices
affect predictions; they can be expensive, so they run separately from
the [routine tests](../README.md#running). Each study below has a tracked
page with its measurements and limits, a driver script where one exists,
and saved records under [`results/`](results).

How the saved records work:

- [`results/MANIFEST.json`](results/MANIFEST.json) pins every record with
  its SHA-256 hash, the study it belongs to, and what it holds.
- The BACCO records carry their own hashes in
  [results/bacco/execution.json](results/bacco/execution.json).
- Two execution records live beside the study records: the
  archived-geometry CLI record `estimator_execution.json`
  ([Estimator conventions](#estimator)) and
  [results/feedback_scenarios_validation.json](results/feedback_scenarios_validation.json),
  the input hashes and scope of the executed
  [EXAMPLE_FEEDBACK_SCENARIOS.ipynb](../../EXAMPLE_FEEDBACK_SCENARIOS.ipynb).
- The dated record
  [nfw_dimensionless_domain_20261119.json](nfw_dimensionless_domain_20261119.json)
  sits beside the study pages. It pins the 70-digit arbitrary-precision
  reference run of the covariance NFW-profile test
  (`tests/covariance/test_physical_covariance.py`) to a named core
  revision.
- Regeneration commands write under the local `chains/` directory, which
  Git ignores; the files in `results/` are the versioned evidence. A
  deliberate update replaces the record and its manifest entry together,
  with the reason in the study page. Do not overwrite a saved record to
  make a changed number pass.

Every command below runs from `Cocoa/` with the
[test environment](../README.md#running) set: serial BLAS, at most four
OpenMP workers, and one study process at a time. Where a driver takes
`--threads`, pass at most four; the BiHalofit drivers refuse more.

1. [Angular orders](#angular)
2. [Fisher accuracy](#fisher)
3. [Interpolation for the Y3 demonstration](#interpolation)
4. [Source reconstruction and photo-z derivatives](#sources)
5. [BACCO feedback responses](#bacco)
6. [BiHalofit tables and the Y3 joint mean](#bihalofit)
7. [Estimator conventions](#estimator)
8. [E and B after finite triangle cuts](#finite_eb)
9. [Joint IA conventions](#ia_conventions)
10. [The background distance derivative](#bridge)
11. [Stretched-edge conditioning](#stretched_edge)
12. [Shared-variance acceptance](#shared_variance)
13. [Cobaya provider and state checks](#cobaya_state)
14. [Nautilus checkpoint helper](#helpers)
15. [Paper-reproduction targets](#paper_targets)
16. [Lensing counterterms of the Map3 rows](#lensing_counterterms)

## Angular orders <a name="angular"></a>

This study measures the covariance-metric distance
$`D^2=(d_a-d_b)^{\mathsf T}C^{-1}(d_a-d_b)`$ between 480-row predictions
when the Legendre degree $`L`$, the Fourier order $`M`$, the prepared
angular samples and the coupling interpolation change from the inherited
baseline, for NLA and TATT. An independent Gauss-Legendre integral also
checks the geometric coupling at every $`L`$ through 50 and $`M`$ through
100. The cases, measurements and limits are in
[the angular-order study](angular_order_results.md).

To rerun it, open
[EXAMPLE_FISHER_ACCURACY.ipynb](../../EXAMPLE_FISHER_ACCURACY.ipynb),
choose the numbered NLA or TATT example, and run its final angular-order
section; outputs go below `chains/fisher_accuracy/`.

The related Legendre-cutoff check
[fisher_lmax_convergence.py](fisher_lmax_convergence.py) recomputes the
IA-notebook Fisher derivatives at `map_lmax: 50` and compares them with
the saved `map_lmax: 20` results:

```bash
python projects/des_3pcf/tests/studies/fisher_lmax_convergence.py
```

The run takes a few hours and writes `chains/fisher_lmax50/`; the
printed derivative and forecast ratios are the result.

Saved records:
[results/nla_angular_orders/summary.json](results/nla_angular_orders/summary.json),
[results/tatt_angular_orders/summary.json](results/tatt_angular_orders/summary.json),
[results/high_order_coupling_check.json](results/high_order_coupling_check.json).

## Fisher accuracy <a name="fisher"></a>

This study measures how the demonstration NLA and TATT Fisher forecasts
respond to the derivative step (spacings $`h/4`$ through $`2h`$) and to
triangle-grid refinement: full derivative matrices, screening-column
substitutions and the diagonal-noise screening, with every distance taken
in the full joint covariance metric. The measurements and their limits
are in [the accuracy record](fisher_accuracy_validation.md); the
executable presentation is
[EXAMPLE_FISHER_ACCURACY.ipynb](../../EXAMPLE_FISHER_ACCURACY.ipynb).

Saved records: the array diagnostics in
[results/fisher_array_diagnostics/](results/fisher_array_diagnostics),
the step studies in
[results/nla_triangle_step_study/](results/nla_triangle_step_study) and
[results/tatt_triangle_step_study/](results/tatt_triangle_step_study),
the quarter-step results in [results/nla_full_h4/](results/nla_full_h4)
and [results/tatt_full_h4/](results/tatt_full_h4), and
[results/baseline_refresh_comparison.json](results/baseline_refresh_comparison.json),
which records that the refreshed baselines reproduce all 31 preserved
arrays bit for bit.

## Interpolation for the Y3 demonstration <a name="interpolation"></a>

This study measures the interpolation errors of the projected-bispectrum
and multipole tables and the resulting changes of all 80 aperture rows,
after the signed-residual and shape-chart corrections. It also records
why the first TATT demonstration Fisher was rejected. The measurements
are in [the interpolation record](interpolation_validation.md).

No driver in this repository regenerates these tables; the saved
records are the evidence:
[results/projection_stretched_diagnostic.npz](results/projection_stretched_diagnostic.npz),
[results/residual_mean_diagnostic.npz](results/residual_mean_diagnostic.npz),
[results/multipole_mixed_diagnostic.npz](results/multipole_mixed_diagnostic.npz)
and [results/projection_mean_convergence/](results/projection_mean_convergence).

## Source reconstruction and photo-z derivatives <a name="sources"></a>

This study measures how the source reconstruction (linear against
measured-edge PCHIP), the source, kernel and line-of-sight node counts,
and the photo-z displacement size change the 480-row mean and its `dz1`
derivative in the joint covariance metric. It supplies the source
baseline that the demonstration Fisher configurations declare. The
measurements are in [the source record](source_policy_validation.md).

No driver in this repository reruns the six cases. The evidence is
[results/source_policy_convergence/](results/source_policy_convergence)
and [results/source_combined_convergence/](results/source_combined_convergence).

## BACCO feedback responses <a name="bacco"></a>

This study measures a five-parameter joint Fisher forecast of two-point
shear with and without Map3, using independently emulated power and
bispectrum feedback responses, and compares the neutrino, continuation
and interpolation prescriptions. The measurements are in
[the BACCO record](bacco_validation.md); the
[example commands](../../README.md#feedback) run its notebook and
off-grid interpolation check.

The integration check
[bacco_cobaya_joint_check.py](bacco_cobaya_joint_check.py) evaluates the
BACCO example through the actual DES joint likelihood (no sampler, no
forecast):

```bash
python projects/des_3pcf/tests/studies/bacco_cobaya_joint_check.py
```

The script enables the example's commented BACCO options itself and
stops with an error naming every option it could not enable, so a
reorganized yaml cannot be checked silently without BACCO. It writes
`chains/bacco_cobaya_joint_check.txt`.

Saved records in [results/bacco/](results/bacco): `execution.json`,
`fisher_summary.json`, `interpolation_summary.json`,
`interpolation_samples.npz` and the exported figures.

## BiHalofit tables and the Y3 joint mean <a name="bihalofit"></a>

This study measures the supplied-table errors of the BiHalofit route in a
controlled four-row joint example, then the full 480-row DES Y3 mean
comparison between the supplied and internal routes. The measurements and
limits are in [the BiHalofit record](bihalofit_validation.md).

The table study is [bihalofit_refinement.py](bihalofit_refinement.py);
`--extension` names the folder holding the compiled interface and
`--threads` accepts one through four:

```bash
python projects/des_3pcf/tests/studies/bihalofit_refinement.py \
    --extension projects/des_3pcf/interface \
    --output projects/des_3pcf/chains/bihalofit_refinement --threads 4
```

The provider check [bihalofit_cobaya_check.py](bihalofit_cobaya_check.py)
runs a small real Cobaya/CAMB/BiHalofit graph without a survey:

```bash
python projects/des_3pcf/tests/studies/bihalofit_cobaya_check.py --output <new folder>
```

Saved records:
[results/bihalofit_refinement.json](results/bihalofit_refinement.json),
[results/bihalofit_joint_y3.json](results/bihalofit_joint_y3.json),
[results/bihalofit_cobaya_provider.json](results/bihalofit_cobaya_provider.json).

## Estimator conventions <a name="estimator"></a>

This review separates what the publication specifies, what the pinned
theory code computes, and what the downloaded measurement files can
recover: radial binning, angular sampling, pixel window and
representative side lengths. It inspects pinned sources and runs no
physical model; the comparisons are in
[the conventions page](estimator_conventions.md).

The related execution record
[results/estimator_execution.json](results/estimator_execution.json)
holds the configuration, window and result hashes of the
archived-geometry CLI evaluation of all 480 rows. It is an execution
record, not an angular-convergence claim.

## E and B after finite triangle cuts <a name="finite_eb"></a>

This note derives why truncating the aperture weights in a finite
side-angle-side integral can remove the exact E/B separation of the ideal
third moment, and specifies the response test for the omitted single-B
bispectra. The derivation is [the E/B page](finite_window_eb.md). It is
analytic: there is no driver and no saved record, and no nonzero
correction has been established for the project's weights.

## Joint IA conventions <a name="ia_conventions"></a>

This review checks that the Python and C routes assign the same physical
meaning to the intrinsic-alignment coefficients $`a_1`$, $`a_2`$,
$`\eta_1`$, $`\eta_2`$ and $`b_{\rm TA}`$, including normalization,
pivot, stored signs and the factor of five. The inspected definitions and
file lines are in [the conventions page](joint_ia_conventions.md). It is
a source review with no driver and no saved record; the two routes'
numerical kernels keep their own convergence checks.

## The background distance derivative <a name="bridge"></a>

This study measures the error of the bridge's finite-difference
$`dz/d\chi`$ conversion against an independently differentiable distance,
and its effect on the intrinsic-alignment observables that consume it.
The derivation, measured rates and permanent-test allowances are in
[the bridge page](bridge_background_analytic.md); the permanent test is
[test_bridge_background_analytic.py](../test_bridge_background_analytic.py).
The saved record is
[results/bridge_background_analytic.json](results/bridge_background_analytic.json).

## Stretched-edge conditioning <a name="stretched_edge"></a>

This diagnostic measures prepared-against-direct residual ratios of the
stretched PUV shape chart at six nearly flattened triangles, where a
one-ulp change of a side ratio moves the transformed coordinate by a few
times $`10^{-9}`$. The measured ratios and the resulting test policy are
in [the conditioning page](stretched_edge_conditioning.md). It reuses the
controlled spectra of the shared test harness
([cocoa_test_utils.py](../cocoa_test_utils.py)), the same tables the
data_vector physics tests use.

The saved record
[results/stretched_edge_conditioning.json](results/stretched_edge_conditioning.json)
is written by the driver
[stretched_edge_conditioning.py](stretched_edge_conditioning.py). The
driver refuses to overwrite an existing file, so a rerun names a new
output:

```bash
python projects/des_3pcf/tests/studies/stretched_edge_conditioning.py \
    --output projects/des_3pcf/chains/stretched_edge_conditioning.json
```

## Shared-variance acceptance <a name="shared_variance"></a>

This record answers whether the shared CosmoLike smoothing route may
replace the local reference variance calculation in the full NLA and TATT
forecasts: on refined CAMB inputs the acceptance comparisons pass, and
the local route stays the default. The criteria, the measured comparisons
and the diagnosis of the first failure are in
[the shared-variance record](shared_variance_validation.md); the current
acceptance statement is in
[shared smoothing controls](../../../../external_modules/code/cosmolike_core/cosmolike/3pcf/README.md#shared-smoothing).

The comparison outputs are committed byte copies in
[results/shared_variance/](results/shared_variance), pinned with their
source revisions and hashes by
[results/shared_variance/provenance.json](results/shared_variance/provenance.json).
The reader
[shared_variance_records.py](shared_variance_records.py) checks every
file against provenance.json, recomputes the maxima and pass decisions,
and prints every number the study page quotes:

```bash
python projects/des_3pcf/tests/studies/shared_variance_records.py
```

## Cobaya provider and state checks <a name="cobaya_state"></a>

The [joint check](cobaya_joint_check.py) loads the NLA and TATT example
YAMLs with their CAMB and bispectrum theory components. It compares the
result with the fixed synthetic input, then changes the IA amplitude,
source redshift shift and matter density separately. Each change must
affect the prediction, and restoring the parameters must restore its
bytes. This checks provider wiring and retained state; it does not
establish numerical convergence or agreement with observed DES
measurements.

```bash
python projects/des_3pcf/tests/studies/cobaya_joint_check.py --threads 4
```

The run starts no sampler and writes `chains/cobaya_joint_check.txt`.
Completed validation is recorded in [VALIDATION.md](../VALIDATION.md).

## Nautilus checkpoint helper <a name="helpers"></a>

The helper
[nautilus_gaussian_validation.py](nautilus_gaussian_validation.py)
evaluates no cosmology: it exercises the installed Nautilus checkpoint
API on an analytic two-parameter Gaussian with known posterior and
evidence. The first run stops early, and a new sampler resumes its HDF5
checkpoint. The output directory must be new; the helper never
overwrites an earlier record:

```bash
python projects/des_3pcf/tests/studies/nautilus_gaussian_validation.py --output <new folder>
```

## Paper-reproduction targets <a name="paper_targets"></a>

[The targets page](paper_reproduction_targets.md) lists the published
figures and inference results the project aims to reproduce, the
acceptance condition for each, and the inputs still missing for an exact
reproduction. It is a specification of open targets, not a study: it
records no completed reproductions and has no driver or saved record.

## Lensing counterterms of the Map3 rows <a name="lensing_counterterms"></a>

This study measures the optional
[lensing-counterterm](../../README.md#lensing_counterterms) model of the
Map3 rows: the accuracy of the six templates for three cutoffs, three
template distance limits and three orders; the agreement with a
separately written prototype of the method; the DES Y3 rows of case 3
with and without the option; and the dependence of the mean inverse
source distance on the source grid. The equations, tables and limits are in
[the counterterm page](lensing_counterterms_validation.md); the permanent
test is [test_lensing_counterterms.py](../test_lensing_counterterms.py).

The driver
[lensing_counterterms_validation.py](lensing_counterterms_validation.py)
writes one record per part:

| Part | Saved record |
|---|---|
| `scan` | [results/lensing_counterterms_scan.json](results/lensing_counterterms_scan.json) |
| `handout` | [results/lensing_counterterms_prototype.json](results/lensing_counterterms_prototype.json) |
| `switch` | [results/lensing_counterterms_switch.json](results/lensing_counterterms_switch.json) |
| `grid` | [results/lensing_counterterms_grid.json](results/lensing_counterterms_grid.json) |

```bash
python projects/des_3pcf/tests/studies/lensing_counterterms_validation.py \
    --part switch \
    --output projects/des_3pcf/chains/lensing_counterterms_switch.json
```

The part `handout` reads the prototype's reference files from a folder
outside the repository, named with `--handout`.
