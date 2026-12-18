# Lensing counterterms of the Map3 rows

With `lensing_counterterms: true` the likelihood trusts the matter
bispectrum only on triangles with every side at or below a wavenumber
cutoff $`\Lambda`$. Six fixed templates, each with one amplitude, describe
the rest of every Map3 row. This study measures how well the templates
reproduce the part they replace, compares the implementation with a
separately written prototype of the method, and compares the DES Y3 rows
of case 3 with and without the option.

The driver is
[lensing_counterterms_validation.py](lensing_counterterms_validation.py);
the permanent tests are in
[test_lensing_counterterms.py](../test_lensing_counterterms.py).

1. [The model](#model)
2. [Template accuracy over cutoff and order](#scan)
3. [Comparison with a separately written prototype](#prototype)
4. [The DES Y3 rows with and without the option](#switch)
5. [Limits](#limits)

## The model <a name="model"></a>

Let $`\kappa_a(\chi)`$ be the lensing kernel of source bin $`a`$ (plus the
NLA term) divided by $`\chi(1+z)`$. The projected bispectrum of the bins
$`(a,b,c)`$ is

```math
b_{abc}(\ell_1,\ell_2,\ell_3)=\int d\ln\chi\;
\kappa_a\kappa_b\kappa_c\,(1+z)^3\,
B\!\left(\frac{\ell_1}{\chi},\frac{\ell_2}{\chi},\frac{\ell_3}{\chi};z\right).
```

A triangle with longest multipole $`\ell_c`$ has a side above $`\Lambda`$
only at $`\chi<\ell_c/\Lambda`$. The "IR" part is the integral above
started at $`\chi=\ell_c/\Lambda`$; the "UV" part is the remainder, which
comes from nearby lenses. There the lensing kernel is a straight line,
$`\kappa_a=A(1-m_a\chi)`$, with $`A=\tfrac32\Omega_{\rm m}(H_0/c)^2`$ and
$`m_a=\langle 1/\chi\rangle_a`$ the mean inverse distance of the sources.
With the Taylor series $`(1+z)^3B=\sum_o\chi^o b_o`$ at $`\chi=0`$,

```math
b^{\rm UV}_{abc}\simeq A^3\sum_k(-1)^{n_k}e_{n_k}(m_a,m_b,m_c)\,t_k,
\qquad
t_k=\int_{\chi<\min(\ell_c/\Lambda,\,\chi_*)}d\ln\chi\;\chi^{p_k}\,
b_{o_k}\!\left(\frac{\ell}{\chi}\right),
```

where $`e_n`$ are the elementary symmetric polynomials, $`n_k=p_k-o_k`$,
and $`\chi_*`$ is the largest lens distance the expansion is used at. The
six templates are $`(p,o)=(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)`$: the
orders $`N=p+3=3,4,5`$ of the expansion.

Every part goes through the measurement's own route: Legendre coefficients
in the angle between two multipole legs, then the three-point function on
the measured side bins, then Map3. The cut depends on $`\ell_3`$, so it is
applied before the Legendre integral. A Map3 row of the likelihood is

```math
\text{IR row}+\sum_{k=1}^{6}c_k\,A^3(-1)^{n_k}e_{n_k}T_k ,
```

with $`T_k`$ the transformed template and $`c_k`$ the amplitudes
`DES_LCT_1` to `DES_LCT_6`; $`c_k=1`$ is the prediction of the
gravity-only bispectrum. The comment block "Lensing counterterms for the
Map3 rows" of [interface.cpp](../../interface/interface.cpp) writes the
numerical rules.

## Template accuracy over cutoff and order <a name="scan"></a>

The scan uses the DES Y3 source $`n(z)`$ at the fiducial point of
[EXAMPLE_EVALUATE3.yaml](../../EXAMPLE_EVALUATE3.yaml), pure lensing, and
a wider transform than the Y3 measurement: 30 side bins from 0.5 to 400
arcmin and eight aperture radii from 10 to 113 arcmin. The record is
[results/lensing_counterterms_scan.json](results/lensing_counterterms_scan.json).

```bash
python projects/des_3pcf/tests/studies/lensing_counterterms_validation.py \
    --part scan \
    --output projects/des_3pcf/chains/lensing_counterterms_scan.json
```

Median over the 20 source triplets of the UV share of the full row, in
percent:

| $`\Lambda`$ [h/Mpc] | 10' | 14' | 20' | 28' | 40' | 56' | 80' | 113' |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 99.8 | 99.0 | 94.8 | 83.7 | 64.1 | 43.9 | 26.8 | 17.7 |
| 0.5 | 97.9 | 92.1 | 78.1 | 59.2 | 38.5 | 23.0 | 12.6 | 7.9 |
| 1.0 | 77.5 | 60.3 | 41.2 | 25.9 | 14.4 | 7.8 | 4.0 | 2.4 |

Median of |templates at unit amplitude - UV| in percent of the full row,
for $`\chi_*=600`$ Mpc/h and the cumulative orders $`N`$:

| $`\Lambda`$ | $`N`$ | 10' | 14' | 20' | 28' | 40' | 56' | 80' | 113' |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 3 | 167.95 | 160.78 | 149.41 | 137.06 | 107.35 | 58.19 | 22.27 | 10.00 |
| 0.3 | 4 | 132.07 | 121.44 | 106.26 | 85.12 | 51.81 | 20.32 | 5.08 | 1.62 |
| 0.3 | 5 | 38.28 | 35.12 | 30.71 | 20.15 | 7.01 | 1.97 | 0.42 | 0.21 |
| 0.5 | 3 | 169.78 | 164.60 | 144.92 | 97.67 | 42.17 | 15.90 | 5.60 | 2.47 |
| 0.5 | 4 | 129.71 | 113.15 | 82.91 | 43.31 | 12.80 | 3.19 | 0.76 | 0.28 |
| 0.5 | 5 | 35.81 | 26.62 | 12.22 | 3.18 | 0.61 | 0.16 | 0.07 | 0.05 |
| 1.0 | 3 | 162.56 | 112.88 | 50.19 | 19.63 | 6.92 | 2.44 | 0.81 | 0.38 |
| 1.0 | 4 | 98.59 | 53.34 | 16.33 | 4.20 | 0.98 | 0.22 | 0.04 | 0.05 |
| 1.0 | 5 | 14.02 | 3.47 | 0.57 | 0.22 | 0.03 | 0.02 | 0.00 | 0.02 |

The error falls with radius and with each order, as the expansion
predicts. A triplet is called usable from radius $`R`$ when the error is
below 5 percent at $`R`$ and at every larger radius. With all six
templates and $`\chi_*=600`$ Mpc/h the median first usable radius is 56
arcmin at $`\Lambda=0.3`$, 28 arcmin at 0.5 and 14 arcmin at 1.0 h/Mpc.

Two internal checks are part of the record:

- IR + UV equals the full integral to better than
  $`1.6\times10^{-4}`$ of the row for every cutoff (`closure_max`).
- The full integral of this route differs from the standard Map3 block of
  the likelihood by -1.9 to +1.4 percent (`full_over_core`). The
  [prototype comparison](#prototype) and the [limits](#limits) discuss
  this difference.

## Comparison with a separately written prototype <a name="prototype"></a>

A separately written prototype of the method exists for the DES Y6 source
$`n(z)`$: its own line-of-sight and Legendre integrals, pushed through the
same `aperture_from_multipoles` transform with 25 side bins from 0.5 to
200 arcmin, Legendre degree 50 and 30 radii from 1 to 120 arcmin. The
comparison therefore tests the counterterm integrals of this project, not
the transform, which both share. The prototype's reference files
(`data/map3_lct_desy6.npz` and `data/nz_desy6.npz`) are not part of this
repository; the driver reads them from the folder named with `--handout`
and records their checksums (`prototype_files_sha256`).

```bash
python projects/des_3pcf/tests/studies/lensing_counterterms_validation.py \
    --part handout \
    --handout /path/to/map3_lensing_counterterms_handout \
    --output projects/des_3pcf/chains/lensing_counterterms_prototype.json
```

The run sets the prototype's cosmology and its three degenerate massive
neutrinos; $`\sigma_8`$ then is 0.81233 against the prototype's 0.81227
(`sigma8`, `prototype_sigma8`). The record
[results/lensing_counterterms_prototype.json](results/lensing_counterterms_prototype.json)
holds the ratios of this project's values to the prototype's, over the 20
triplets and the radii from 5 to 80 arcmin:

| Quantity | Median ratio | Smallest | Largest |
|---|---|---|---|
| $`A`$ | 1.000005 | | |
| $`m_a`$ (four bins) | | 1.0003 | 1.0011 |
| Full Map3 | 1.0015 | 1.0005 | 1.0035 |
| UV part, $`\Lambda=0.3`$ | 1.0011 | 1.0001 | 1.0036 |
| UV part, $`\Lambda=0.5`$ | 1.0011 | 1.0000 | 1.0036 |
| UV part, $`\Lambda=1.0`$ | 1.0008 | 0.9994 | 1.0036 |
| Six templates summed, nine $`(\Lambda,\chi_*)`$ pairs | 0.9991 to 0.9997 | 0.9957 | 1.0020 |

The $`m_a`$ differ by the rule in the first redshift cell, where $`n`$
and $`\chi`$ both vanish at the observer: this project takes $`n/\chi`$
there from the next node, the limit of a linear rise of both.

A single template changes sign along the radius, so its record is the
largest difference in units of the template's largest value: at most 2.1
percent over all templates and settings
(`template_difference_to_prototype`).

Median first usable radius in arcmin with all six templates (5 percent
threshold). The driver applies one rule to this project's rows
(`first_usable_radius`) and to the prototype's own arrays
(`prototype_first_usable_radius`); the medians agree to every digit shown:

| $`\Lambda`$ | $`\chi_*=400`$ | $`\chi_*=600`$ | $`\chi_*=900`$ |
|---|---|---|---|
| 0.3 | 73.1 | 52.6 | 44.6 |
| 0.5 | 37.8 | 27.2 | 27.2 |
| 1.0 | 19.5 | 14.0 | 11.9 |

At $`\chi_*=900`$ Mpc/h one of the 20 triplets never passes the
threshold, in both sets of rows; the medians of that column are over the
other 19.

In the same run the full integral differs from the likelihood's standard
Map3 block by -1.6 to +0.9 percent. The two direct integrals agree with
each other to 0.4 percent, so this difference belongs to the standard
block at its default accuracy settings.

## The DES Y3 rows with and without the option <a name="switch"></a>

The shipped file
[des_y3_lensing_counterterms.json](../../data/des_y3_lensing_counterterms.json)
has $`\Lambda=1`$ h/Mpc and $`\chi_*=600`$ Mpc/h for the Y3 radii 7, 14,
25 and 40 arcmin. It keeps 51 of the 80 Map3 rows: none at 7 arcmin, 13
of 20 at 14 arcmin, and 19 of 20 at 25 and at 40 arcmin (the triplet of
three first bins fails everywhere). The part `switch` evaluates case 3
with the option off and on; the record is
[results/lensing_counterterms_switch.json](results/lensing_counterterms_switch.json).

```bash
python projects/des_3pcf/tests/studies/lensing_counterterms_validation.py \
    --part switch \
    --output projects/des_3pcf/chains/lensing_counterterms_switch.json
```

The data vector of case 3 is the standard model's own mean, so the
$`\chi^2`$ of the counterterm model against it measures the distance
between the two models at the fiducial point. The $`\chi^2`$ values of
this table use the joint xi + Map3 covariance of the dataset, restricted
to the xi rows and the kept Map3 rows.

| Quantity | Value |
|---|---|
| xi rows, largest relative difference | 0 |
| $`\chi^2`$ between the models, kept rows, covariance unchanged | 0.14 |
| The same with the amplitudes marginalized (prior width 0.4) | 0.07 |
| Largest row difference in units of its standard deviation | 0.15 |
| Seconds per new cosmology, option off (4 threads) | 17.5 |
| Seconds per new cosmology, option on (4 threads) | 20.3 |
| Change of the kept rows with every quadrature size refined by 2 | IR $`5\times10^{-5}`$, UV $`1.6\times10^{-4}`$ of the row |

Kept rows by radius (smallest, median and largest ratio):

| Radius | Kept | Counterterm model / standard | Direct full integral / standard | Largest template error | Largest UV alignment share |
|---|---|---|---|---|---|
| 14' | 13 | 0.942, 0.974, 1.003 | 0.984, 0.991, 1.001 | 3.7 % | 3.5 % |
| 25' | 19 | 0.969, 0.981, 0.991 | 0.980, 0.987, 0.997 | 1.2 % | 1.8 % |
| 40' | 19 | 0.969, 0.975, 0.998 | 0.980, 0.984, 0.994 | 1.5 % | 1.1 % |

Three effects separate the two models at unit amplitudes: the difference
between the direct integral and the standard block (third column), the
template error (fourth) and the alignment part of the UV rows, which the
templates do not hold (fifth; see [limits](#limits)).

The last part of the record changes the data: the UV part of every Map3
row is multiplied by $`s`$, as a small-scale effect the gravity-only
bispectrum misses would do, and the xi rows stay fixed. The $`\chi^2`$ of
the 51 kept rows, with the Map3 block of the covariance alone, is

| $`s`$ | Model with the full integral | Counterterms, marginalized | Counterterms, amplitudes fitted |
|---|---|---|---|
| 0.5 | 2.31 | 0.36 | 0.002 |
| 0.8 | 0.37 | 0.07 | 0.004 |
| 1.2 | 0.37 | 0.11 | 0.010 |

The six amplitudes absorb a change of the UV part; the Y3 Map3 errors
are large enough that the standard model's $`\chi^2`$ stays small too.

## Limits <a name="limits"></a>

- The templates are computed once, at the fiducial cosmology of the
  file, and do not follow the sampled cosmology. $`A`$ and $`m_a`$ follow
  the cosmology and the photo-z shifts at every point.
- The intrinsic-alignment kernels enter the IR integral with the cut.
  Their UV part has no template: at the fiducial NLA amplitude of case 3
  it is up to 3.5 percent of a kept row. The TATT terms beyond NLA are
  added uncut from the standard block.
- The option is refused together with either baryonic feedback option,
  and the analytic marginalization is refused with `mock_count > 0`.
- The direct integral and the standard Map3 block differ by up to 2
  percent on these rows. With the option on, the IR rows use the direct
  integral; a comparison of chains with and without the option includes
  this difference.
- The Y3 aperture radii reach only $`\Lambda=1`$ h/Mpc. At
  $`\Lambda=0.3`$ h/Mpc the templates need radii of about 50 arcmin and
  more.
- The EMUL2 route (`use_emulator: 2`) reads the same file; no run of it
  with the option on is recorded here.
- $`m_a`$ weights the sources by $`1/\chi`$ and diverges logarithmically
  for an $`n(z)`$ that does not vanish toward the observer. A negative
  photo-z shift moves sources there, and the likelihood sets
  $`n(0)=0`$ on its source grid. With every shift at -0.018, $`m_1`$ is
  24 percent above its unshifted value and changes by 1.2 percent when
  `source_nz` is doubled (0.2 to 0.6 percent for the other bins); with no
  shift the change is below $`10^{-6}`$. The part `grid` of the driver
  writes this record,
  [results/lensing_counterterms_grid.json](results/lensing_counterterms_grid.json).
- The cut integrals read the bispectrum table of the theory block down
  to $`z=0`$ (the standard block starts at its first line-of-sight node),
  and the UV and full parts read it up to $`k=1000`$ h/Mpc. With a table
  that does not cover a requested point the core ends the process; the
  bihalofit block's default redshift axis starts at 0.
- The component tests check the lensing kernels against integrals
  written in the test. The NLA term of the kernel inside the cut integral
  has no such reference; it is covered only by the comparison of whole
  rows with the standard block in the table above.
