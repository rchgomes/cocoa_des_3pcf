"""Check the lensing counterterms of the Map3 rows.

With `lensing_counterterms: true` the likelihood models a Map3 row as the
"IR" integral of the matter bispectrum (triangles with every side at or
below a wavenumber cutoff Lambda) plus six templates for the rest. The
native functions are in the block "Lensing counterterms for the Map3 rows"
of interface/interface.cpp, which writes the equations.

The component checks need no CAMB run. They hand the native functions a
small stand-in for the transform plan that stores the Legendre coefficients
b_L(l1, l2) it receives, and compare those with integrals written in this
file (their own line-of-sight and Legendre rules):

1. the two kernel constants A and m_a against a quadrature of n(z)/chi(z);
2. the per-row algebra A^3 (-1)^n e_n T_k with shear calibration;
3. the coefficients of the "ir", "uv" and "all" integrals for an analytic
   bispectrum table, the sum rule ir + uv = all, and the row bookkeeping;
4. the coefficients of the six templates for a table whose Taylor series
   in distance is known in closed form;
5. the covariance term of the analytic marginalization;
6. refusals with their diagnostics.

The last tests run EXAMPLE_EVALUATE3 (CAMB, the bispectrum block and the
joint xi + Map3 likelihood) with the counterterms on: the rows must be
linear in the amplitudes with the templates of the shipped file as slopes
and stay within a few per cent of the standard Map3 rows, the cut rows
must leave the chi2, and the analytic marginalization must equal the stated
covariance term.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_lensing_counterterms.py
"""

import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from theory.bihalofit.variance import reference_physics_model

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name (every Cocoa project names
# its harness cocoa_test_utils.py).
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "cocoa_test_utils.py",
    )
    harness_spec = importlib.util.spec_from_file_location(HARNESS_NAME, harness_path)
    sys.modules[HARNESS_NAME] = importlib.util.module_from_spec(harness_spec)
    try:
        harness_spec.loader.exec_module(sys.modules[HARNESS_NAME])
    except BaseException:
        del sys.modules[HARNESS_NAME]
        raise
u = sys.modules[HARNESS_NAME]

PROJECT = Path(__file__).resolve().parents[1]
COCOA = PROJECT.parents[1]
LIKELIHOOD = "des_3pcf.joint_shear"
COUNTERTERM_FILE = "des_y3_lensing_counterterms.json"

# The interface's constants (LCT_LIGHT_SPEED, LCT_KMAX and the template
# orders), repeated here so a change there fails these tests.
LIGHT_SPEED = 299792.0
KMAX = 1000.0
TEMPLATE_P = (0, 1, 1, 2, 2, 2)
TEMPLATE_O = (0, 0, 1, 0, 1, 2)

# Multipole grid of the stand-in plan and the Legendre degree.
ELL = np.geomspace(
    start=20.0,
    stop=1500.0,
    num=14,
)
LMAX = 5


def aligned_dlnell(refinement):
    """Coarse-grid step that puts a coarse node on every ELL node.

    The native functions compute the coefficients on a coarse grid, uniform
    in ln ell from the first to the last multipole with signal, and read the
    plan's multipoles from it by cubic interpolation. The coarse grid has
    ceil(range/dlnell) intervals; this step gives `refinement` intervals
    per ELL interval for the full grid and for every leading part of it, so
    the comparison at the ELL nodes involves no interpolation.

    Returns:
      dlnell.
    """
    intervals = (ELL.size - 1) * refinement
    return float(np.log(ELL[-1] / ELL[0]) / (intervals - 0.5))


# Pairs (i, j) of ELL indices whose coefficients are compared: equal legs,
# unequal legs in both orders, and a squeezed pair.
PAIRS = (
    (0, 0),
    (5, 2),
    (2, 5),
    (9, 9),
    (11, 3),
    (11, 10),
)


# Pairs whose angle integral crosses l3 = 300, the third side at which the
# upper limit of a template changes from l3/Lambda to chi* for Lambda = 0.3
# and chi* = 1000: the native rule then needs a third panel edge there.
# The larger leg is more than twice the smaller, so the third side is never
# the shortest and the order of the sides (which the toy tables depend on)
# changes only at the edge the native rule already has.
KINK_PAIRS = (
    (8, 5),
    (8, 4),
)


class RecordingPlan:
    """Stand-in for the transform plan of the native functions.

    The native functions call plan.aperture_from_multipoles(b_l,
    weights_real, weights_imag) once per component and read one Map3 value
    per unique radius triplet from the result. This class keeps a copy of
    every b_l [lmax + 1, nell, nell] and returns the next row of `values`.
    """

    def __init__(
        self,
        values,  # Map3 to return per call [ncall, nfilter]
    ):
        """Keep the values to return and start an empty record."""
        self.values = np.asarray(values, dtype=np.float64)
        self.multipoles = []

    def aperture_from_multipoles(
        self,
        b_l,  # Legendre coefficients [lmax + 1, nell, nell]
        weights_real,  # unused
        weights_imag,  # unused
    ):
        """Store b_l and return the Map3 values of this call [nfilter]."""
        self.multipoles.append(np.array(b_l, copy=True))
        return self.values[len(self.multipoles) - 1]


def table_bispectrum(
    sides,  # triangle sides [n, 3] in h/Mpc, any order
    redshifts,  # one redshift per triangle [n]
):
    """The analytic B of u.baseline_input(): ln B is multilinear in the
    table coordinates (z, ln k, ln u, v) of the sorted sides a <= b <= c,
    k = b, u = a/b, v = (c - b)/a, so the table read is exact off its nodes.

    Returns:
      B [n] in (Mpc/h)^6.
    """
    ordered = np.sort(sides, axis=1)
    logk = np.log(ordered[:, 1])
    logu = np.log(ordered[:, 0] / ordered[:, 1])
    shape = (ordered[:, 2] - ordered[:, 1]) / ordered[:, 0]
    logarithm = np.log(7.0) + 0.03 * redshifts + 0.02 * logk
    logarithm += 0.01 * logu + 0.04 * shape
    logarithm += 0.005 * redshifts * logk + 0.003 * logu * shape
    return np.exp(logarithm)


def legendre_coefficients(
    l1,  # first leg
    l2,  # second leg
    projected,  # function of (l1, l2, l3 [n]) returning the bispectrum [n]
    kink=0.0,  # third side at which the integration limit changes, or 0
):
    """b_L(l1, l2) = (2L + 1)/2 int dmu P_L(mu) b(l1, l2, l3) for L <= LMAX,
    with l3^2 = l1^2 + l2^2 - 2 l1 l2 mu.

    The integrand has kinks where the order of the three sides changes
    (l3 = larger leg and l3 = smaller leg) and, when the upper limit of the
    line-of-sight integral changes from l3/Lambda to a fixed distance, at
    l3 = kink. The integral is split at each into Gauss-Legendre panels of
    96 nodes.

    Returns:
      coefficients [LMAX + 1].
    """
    small = min(l1, l2)
    large = max(l1, l2)
    breaks = [-1.0, 0.5 * small / large]
    if 1.0 > 0.5 * large / small:
        breaks.append(0.5 * large / small)
    breaks.append(1.0)
    if 0.0 < kink:
        mu_kink = (l1 * l1 + l2 * l2 - kink * kink) / (2.0 * l1 * l2)
        if -1.0 < mu_kink < 1.0:
            breaks.append(mu_kink)
            breaks.sort()
    nodes, weights = np.polynomial.legendre.leggauss(96)
    result = np.zeros(LMAX + 1)
    for panel in range(len(breaks) - 1):
        half = 0.5 * (breaks[panel + 1] - breaks[panel])
        mu = breaks[panel] + half * (nodes + 1.0)
        l3 = np.sqrt(l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * mu)
        values = projected(
            l1=l1,
            l2=l2,
            l3=l3,
        )
        for order in range(LMAX + 1):
            unit = np.zeros(order + 1)
            unit[order] = 1.0
            polynomial = np.polynomial.legendre.legval(mu, unit)
            result[order] += (order + 0.5) * half * np.sum(
                weights * polynomial * values,
            )
    return result


def toy_model(compiled):
    """Physics model with the analytic B table and two source bins.

    Returns:
      (model, radial): the model and its line-of-sight tables (z, chi and
      the lensing efficiency per bin).
    """
    model = reference_physics_model(
        factory=compiled.production.PhysicsModelWithBispectrum,
        **u.supplied_inputs(),
        baseline=u.baseline_input(),
    )
    return model, model.radial()


def lensing_record():
    """Intrinsic-alignment record with every amplitude zero."""
    record = u.alignment_parameters(residual=False)
    record["a1"] = 0.0
    return record


def test_kernel_constants(compiled):
    """A = (3/2) Omega_m (100/c)^2 and m_a = <1/chi>_a.

    The reference m_a integrates n(z)/chi(z) with the analytic distance
    chi = 3000 z/(1 + 0.35 z) by Simpson's rule on the source grid, so it
    shares only the grid with the native trapezoid.
    """
    from scipy.integrate import simpson

    redshift = np.linspace(
        start=0.0,
        stop=3.0,
        num=6001,
    )
    distance = 3000.0 * redshift / (1.0 + 0.35 * redshift)
    sources = np.empty((2, redshift.size))
    sources[0] = redshift**2 * np.exp(-((redshift / 0.5) ** 1.5))
    sources[1] = 4.0 * redshift**2 * np.exp(-((redshift / 0.9) ** 1.5))
    background = np.linspace(
        start=0.0,
        stop=3.0,
        num=301,
    )
    constants = compiled.lensing_counterterm_kernel_constants(
        z=background,
        chi=3000.0 * background / (1.0 + 0.35 * background),
        source_z=redshift,
        sources=sources,
        omega_m=0.31,
    )
    assert constants["A"] == pytest.approx(
        1.5 * 0.31 * (100.0 / LIGHT_SPEED) ** 2,
        rel=1.0e-14,
    )
    expected = np.empty(2)
    for index in range(2):
        # n/chi -> 0 at the observer (n ~ z^2, chi ~ z)
        ratio = np.zeros(redshift.size)
        ratio[1:] = sources[index, 1:] / distance[1:]
        expected[index] = simpson(ratio, x=redshift) / simpson(
            sources[index],
            x=redshift,
        )
    np.testing.assert_allclose(
        actual=constants["m"],
        desired=expected,
        rtol=2.0e-6,
    )
    # the two bins must differ, or a swapped index would pass
    assert constants["m"][0] > 1.2 * constants["m"][1]

    # The first cell. With n = z and chi = 3000 z on a coarse grid from the
    # observer, n/chi = 1/3000 everywhere, so m = (1/3000)/(1/2) exactly
    # when n/chi at the observer takes its value at the next node. A zero
    # there would lose half of the first of 40 cells (1.25 per cent).
    coarse = np.linspace(
        start=0.0,
        stop=1.0,
        num=41,
    )
    linear = compiled.lensing_counterterm_kernel_constants(
        z=background,
        chi=3000.0 * background,
        source_z=coarse,
        sources=coarse[None, :],
        omega_m=0.31,
    )
    assert linear["m"][0] == pytest.approx(1.0 / 1500.0, rel=1.0e-10)


def test_template_rows_algebra(compiled):
    """rows[k] = A^3 (-1)^n e_n(m_a, m_b, m_c) T_k (1 + m_cal)^3 products."""
    redshift = np.linspace(
        start=0.0,
        stop=3.0,
        num=601,
    )
    distance = 3000.0 * redshift / (1.0 + 0.35 * redshift)
    sources = np.empty((3, redshift.size))
    for index in range(3):
        width = 0.4 + 0.3 * index
        sources[index] = redshift**2 * np.exp(-((redshift / width) ** 1.5))
    bins = np.array(
        [
            [
                0,
                1,
                2,
            ],
            [
                2,
                2,
                0,
            ],
            [
                1,
                1,
                1,
            ],
            [
                0,
                1,
                2,
            ],
        ],
        dtype=np.int32,
    )
    # two unique radius triplets, numbered in order of first appearance
    radii = np.array([3.0e-3, 5.0e-3])
    filters = np.array(
        [
            [radii[1], radii[1], radii[1]],
            [radii[0], radii[0], radii[0]],
            [radii[1], radii[1], radii[1]],
            [radii[0], radii[0], radii[0]],
        ],
    )
    column = np.array(
        [
            0,
            1,
            0,
            1,
        ],
    )
    templates = np.array(
        [
            [1.0, -2.0],
            [3.0, 5.0],
            [-7.0, 11.0],
            [13.0, 17.0],
            [19.0, -23.0],
            [29.0, 31.0],
        ],
    )
    calibration = np.array(
        [
            0.02,
            -0.03,
            0.05,
        ],
    )
    arguments = {
        "z": redshift,
        "chi": distance,
        "source_z": redshift,
        "sources": sources,
        "omega_m": 0.29,
    }
    constants = compiled.lensing_counterterm_kernel_constants(**arguments)
    rows = compiled.lensing_counterterm_template_rows(
        templates=templates,
        bins=bins,
        filters=filters,
        calibration=calibration,
        **arguments,
    )
    assert (6, 4) == rows.shape
    for row in range(4):
        m = constants["m"][bins[row]]
        symmetric = (
            1.0,
            m[0] + m[1] + m[2],
            m[0] * m[1] + m[0] * m[2] + m[1] * m[2],
        )
        factor = constants["A"] ** 3 * np.prod(1.0 + calibration[bins[row]])
        for k in range(6):
            n = TEMPLATE_P[k] - TEMPLATE_O[k]
            expected = factor * (-1.0) ** n * symmetric[n] * templates[k, column[row]]
            assert rows[k, row] == pytest.approx(expected, rel=1.0e-13)


def test_cut_multipoles_and_rows(compiled):
    """The "ir", "uv" and "all" coefficients against integrals in this file.

    The reference follows the definition: kappa_a(chi) and z(chi) linear
    between the model's line-of-sight nodes and linear to (A, 0) at the
    observer; a trapezoid rule in ln chi with 3001 nodes between the limits
    of each part. Simpler statements are checked too: ir + uv = all, zero
    IR signal beyond Lambda chi_max, the symmetry of the stored array, and
    the mapping from (source triplet, radius) to rows with calibration.

    The tolerance of 0.3 per cent of each pair's largest coefficient is set
    by this toy model: its kernels are linear between only 25
    line-of-sight nodes, and the native Gauss-Legendre panels do not start
    at those nodes. The largest difference observed is 0.2 per cent, in the
    IR part of a pair close to Lambda chi_max. The panel edge of the angle
    integral at l3 = Lambda chi_max is checked by test_template_multipoles,
    with a tolerance this toy model does not allow.
    """
    cutoff = 0.3
    model, radial = toy_model(compiled)
    record = lensing_record()
    amplitude = 1.5 * 0.3 * (100.0 / LIGHT_SPEED) ** 2
    node_chi = np.concatenate(([0.0], radial["chi"]))
    node_z = np.concatenate(([0.0], radial["z"]))
    chi_max = radial["chi"][-1]

    # rows: two source triplets (the second and third rows share one after
    # sorting) and two radii
    bins = np.array(
        [
            [
                1,
                1,
                1,
            ],
            [
                0,
                0,
                1,
            ],
            [
                1,
                0,
                0,
            ],
            [
                0,
                0,
                1,
            ],
        ],
        dtype=np.int32,
    )
    # three equal radii per row [rad]
    first = np.full(
        shape=3,
        fill_value=2.0e-3,
    )
    second = np.full(
        shape=3,
        fill_value=4.0e-3,
    )
    filters = np.array(
        [
            first,
            first,
            second,
            second,
        ],
    )
    calibration = np.array([0.1, -0.2])
    returned = np.array(
        [
            [10.0, 20.0],
            [30.0, 40.0],
        ],
    )
    compiled.init_lensing_counterterms(
        cutoff=cutoff,
        chi_star=600.0,
        dlnchi=0.05,
        dlnell=aligned_dlnell(refinement=2),
        nmu=128,
        lmax=LMAX,
    )
    weights = np.zeros((2, 4, 1))
    stored = {}
    for part in ("ir", "uv", "all"):
        plan = RecordingPlan(values=returned)
        rows = compiled.lensing_counterterm_cut_rows(
            plan=plan,
            weights_real=weights,
            weights_imag=weights,
            ell=ELL,
            lmax=LMAX,
            model=model,
            ia=record,
            bins=bins,
            filters=filters,
            calibration=calibration,
            part=part,
        )
        # one call per unique sorted triplet, in order of first appearance
        assert 2 == len(plan.multipoles)
        np.testing.assert_allclose(
            actual=rows,
            desired=[
                0.8**3 * 10.0,
                1.1**2 * 0.8 * 30.0,
                1.1**2 * 0.8 * 40.0,
                1.1**2 * 0.8 * 40.0,
            ],
            rtol=1.0e-14,
        )
        stored[part] = np.array(plan.multipoles)
        assert (2, LMAX + 1, ELL.size, ELL.size) == stored[part].shape
        # symmetric under the exchange of the two legs, up to the rounding
        # of the two-axis interpolation
        np.testing.assert_allclose(
            actual=stored[part],
            desired=np.swapaxes(
                stored[part],
                axis1=2,
                axis2=3,
            ),
            rtol=1.0e-12,
        )

    scale = np.max(np.abs(stored["all"]), axis=(1, 2, 3))
    np.testing.assert_allclose(
        actual=(stored["ir"] + stored["uv"]) / scale[:, None, None, None],
        desired=stored["all"] / scale[:, None, None, None],
        atol=2.0e-4,
    )
    # no triangle with a leg above Lambda chi_max has an IR part
    beyond = ELL > cutoff * chi_max
    assert 0 < beyond.sum() < ELL.size - 4
    largest = np.max(np.abs(stored["ir"]))
    assert 0.0 < largest
    assert 1.0e-12 * largest > np.max(np.abs(stored["ir"][:, :, beyond, :]))

    triplets = ((1, 1, 1), (0, 0, 1))
    for part in ("ir", "uv", "all"):
        for component in range(2):
            lens = []
            for leg in triplets[component]:
                lens.append(np.concatenate(([amplitude], radial["lens"][leg])))

            def projected(
                l1,  # first leg
                l2,  # second leg
                l3,  # third sides [n]
            ):
                """Line-of-sight integral of this part and triplet [n]."""
                values = np.zeros(l3.size)
                for index in range(l3.size):
                    longest = max(
                        l1,
                        l2,
                        l3[index],
                    )
                    lower = np.log(longest / KMAX)
                    upper = np.log(chi_max)
                    if "ir" == part:
                        lower = np.log(longest / cutoff)
                    if "uv" == part:
                        upper = min(np.log(longest / cutoff), upper)
                    if not upper > lower:
                        continue
                    x = np.linspace(
                        start=lower,
                        stop=upper,
                        num=3001,
                    )
                    chi = np.exp(x)
                    z = np.interp(
                        x=chi,
                        xp=node_chi,
                        fp=node_z,
                    )
                    kernel = np.ones(chi.size)
                    for leg in range(3):
                        kernel *= np.interp(
                            x=chi,
                            xp=node_chi,
                            fp=lens[leg],
                        )
                    legs = np.array(
                        [
                            l1,
                            l2,
                            l3[index],
                        ],
                    )
                    sides = legs[None, :] / chi[:, None]
                    integrand = kernel * (1.0 + z) ** 3 * table_bispectrum(
                        sides=sides,
                        redshifts=z,
                    )
                    values[index] = np.sum(
                        0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x),
                    )
                return values

            # "ir" and "uv" change their limit at l3 = Lambda chi_max
            kink = cutoff * chi_max
            if "all" == part:
                kink = 0.0
            for i, j in PAIRS:
                if "ir" == part and (beyond[i] or beyond[j]):
                    continue
                expected = legendre_coefficients(
                    l1=ELL[i],
                    l2=ELL[j],
                    projected=projected,
                    kink=kink,
                )
                np.testing.assert_allclose(
                    actual=stored[part][component, :, i, j],
                    desired=expected,
                    rtol=0.0,
                    atol=3.0e-3 * np.max(np.abs(expected)),
                    err_msg=f"part {part}, triplet {component}, pair {(i, j)}",
                )


def template_table():
    """Low-redshift table with a known Taylor series in distance.

    (1 + z)^3 B = amp k^slope u^tilt exp(bend v) (1 + beta1 chi + beta2 chi^2),
    so b_0 is a power law the table read reproduces exactly (ln b_0 is
    linear in ln k, ln u and v), b_1 = beta1 b_0 and b_2 = beta2 b_0.

    Returns:
      (table, chi, numbers): the table dictionary, the distance at its
      redshifts and the constants of the formula.
    """
    numbers = {
        "amp": 3.0e4,
        "slope": -1.7,
        "tilt": 0.3,
        "bend": -0.4,
        "beta1": -2.0e-3,
        "beta2": 5.0e-6,
    }
    redshift = np.linspace(
        start=0.0,
        stop=0.3,
        num=16,
    )
    distance = 3000.0 * redshift / (1.0 + 0.35 * redshift)
    logk = np.linspace(
        start=np.log(1.0e-3),
        stop=np.log(2.0 * KMAX),
        num=9,
    )
    logu = np.linspace(
        start=-9.0,
        stop=0.0,
        num=7,
    )
    shape = np.linspace(
        start=0.0,
        stop=1.0,
        num=5,
    )
    grid = np.meshgrid(
        distance,
        logk,
        logu,
        shape,
        indexing="ij",
    )
    values = np.log(numbers["amp"]) + numbers["slope"] * grid[1]
    values += numbers["tilt"] * grid[2] + numbers["bend"] * grid[3]
    values += np.log(1.0 + numbers["beta1"] * grid[0] + numbers["beta2"] * grid[0] ** 2)
    values -= 3.0 * np.log(1.0 + redshift)[:, None, None, None]
    table = {
        "z": redshift,
        "logk": logk,
        "logu": logu,
        "v": shape,
        "log_bispectrum": values.ravel(order="C"),
    }
    return table, distance, numbers


@pytest.mark.parametrize(
    "chi_star, aligned, nmu",
    [
        (1.0e9, True, 256),
        (5.0, True, 256),
        (1000.0, True, 256),
        (1000.0, True, 32),
        (1.0e9, False, 256),
    ],
)
def test_template_multipoles(
    compiled,
    chi_star,  # largest lens distance: never, always or partly the limit
    aligned,  # True: no interpolation; False: cubic read between nodes
    nmu,  # twice the nodes per panel of the angle integral
):
    """The six templates against their closed form.

    With the power-law table the line-of-sight integral of template (p, o)
    is beta_o amp b^slope u^tilt exp(bend v) [chi^(p - slope)/(p - slope)]
    between chi = l_c/KMAX and min(l_c/Lambda, chi*), with beta_0 = 1. The
    cases are chi* out of reach, chi* below every l_c/Lambda, and chi* =
    1000, which is the limit for the triangles with l_c > Lambda chi* = 300
    only. For the KINK_PAIRS the limit then changes inside the angle
    integral, where the native rule places a panel edge. The case with 16
    nodes per panel (nmu = 32) compares those pairs alone with a tolerance
    of 3e-5: without the edge the rule is wrong by 4e-4 and 9e-5 of the
    largest coefficient of the two pairs (measured for the first template
    with a two-panel rule on the same closed form). The other pairs need
    more nodes: the power-law table has a cusp where the third side
    vanishes or becomes the shortest.

    The limits depend on the longest side, which is the larger leg over
    part of the angle range, so the coefficients have a kink in ln(l1/l2)
    on the diagonal l1 = l2 (for any bispectrum; this table adds its own
    through u and v). The aligned cases compare every pair with no
    interpolation. The other case reads the plan's multipoles between
    coarse nodes and compares the pairs far from the diagonal, where the
    cubic read is accurate; near it the read converges only linearly in
    the coarse step. The validation study records how much the rows of the
    real likelihood change when the coarse step is halved.
    """
    table, distance, numbers = template_table()
    cutoff = 0.3
    pairs = PAIRS
    dlnell = aligned_dlnell(refinement=4)
    tolerance = 2.0e-4
    if 1000.0 == chi_star:
        pairs = PAIRS + KINK_PAIRS
        for i, j in KINK_PAIRS:
            # l3 runs from l1 - l2 to l1 + l2 and passes the kink above l1
            assert ELL[i] < cutoff * chi_star < ELL[i] + ELL[j]
    if 32 == nmu:
        pairs = KINK_PAIRS
        tolerance = 3.0e-5
    if not aligned:
        pairs = []
        for i, j in PAIRS:
            if 3 <= abs(i - j):
                pairs.append((i, j))
        assert 3 == len(pairs)
        dlnell = 0.02
    compiled.init_lensing_counterterms(
        cutoff=cutoff,
        chi_star=chi_star,
        dlnchi=0.2,
        dlnell=dlnell,
        nmu=nmu,
        lmax=LMAX,
    )
    plan = RecordingPlan(values=np.arange(12.0).reshape(6, 2))
    weights = np.zeros((2, 4, 1))
    result = compiled.lensing_counterterm_templates(
        plan=plan,
        weights_real=weights,
        weights_imag=weights,
        ell=ELL,
        lmax=LMAX,
        nfilter=2,
        table=table,
        chi=distance,
    )
    np.testing.assert_array_equal(result, np.arange(12.0).reshape(6, 2))
    stored = np.array(plan.multipoles)
    assert (6, LMAX + 1, ELL.size, ELL.size) == stored.shape
    beta = (1.0, numbers["beta1"], numbers["beta2"])
    for k in range(6):
        power = TEMPLATE_P[k] - numbers["slope"]

        def projected(
            l1,  # first leg
            l2,  # second leg
            l3,  # third sides [n]
        ):
            """Closed form of template k for the triangles (l1, l2, l3) [n]."""
            sides = np.sort(
                np.column_stack(
                    (
                        np.full(
                            shape=l3.size,
                            fill_value=l1,
                        ),
                        np.full(
                            shape=l3.size,
                            fill_value=l2,
                        ),
                        l3,
                    ),
                ),
                axis=1,
            )
            lower = sides[:, 2] / KMAX
            upper = np.minimum(sides[:, 2] / cutoff, chi_star)
            assert np.all(upper > lower)
            shape = numbers["amp"] * sides[:, 1] ** numbers["slope"]
            shape *= (sides[:, 0] / sides[:, 1]) ** numbers["tilt"]
            shape *= np.exp(numbers["bend"] * (sides[:, 2] - sides[:, 1]) / sides[:, 0])
            return beta[TEMPLATE_O[k]] * shape * (upper**power - lower**power) / power

        for i, j in pairs:
            expected = legendre_coefficients(
                l1=ELL[i],
                l2=ELL[j],
                projected=projected,
                kink=cutoff * chi_star,
            )
            np.testing.assert_allclose(
                actual=stored[k, :, i, j],
                desired=expected,
                rtol=0.0,
                atol=tolerance * np.max(np.abs(expected)),
                err_msg=f"template {k}, pair {(i, j)}",
            )


def test_marginalized_covariance(compiled):
    """C' = C + w^2 sum_k t_k t_k^T on the named rows, nothing elsewhere."""
    covariance = np.diag(
        [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
        ],
    )
    covariance[0, 4] = 0.25
    covariance[4, 0] = 0.25
    rows = np.array(
        [
            3,
            1,
            4,
        ],
    )
    templates = np.array(
        [
            [
                1.0,
                -2.0,
                0.5,
            ],
            [
                0.0,
                3.0,
                4.0,
            ],
        ],
    )
    arguments = {
        "covariance": covariance,
        "rows": rows,
        "templates": templates,
        "prior_width": 0.4,
    }
    result = compiled.lensing_counterterm_covariance(**arguments)
    expected = covariance.copy()
    for template in templates:
        for i in range(3):
            for j in range(3):
                expected[rows[i], rows[j]] += 0.16 * template[i] * template[j]
    np.testing.assert_allclose(
        actual=result,
        desired=expected,
        rtol=1.0e-15,
    )
    # the term reaches the rows in the order given (rows[0] = 3)
    assert result[3, 3] == pytest.approx(4.0 + 0.16 * 1.0, rel=1.0e-15)
    assert result[1, 4] == pytest.approx(0.16 * (-1.0 + 12.0), rel=1.0e-15)
    # rows 0 and 2 are not named and keep their entries
    assert 1.0 == result[0, 0] and 0.25 == result[0, 4] and 3.0 == result[2, 2]
    # the input is not changed, and width 0 returns it
    assert 5.0 == covariance[4, 4]
    np.testing.assert_array_equal(
        compiled.lensing_counterterm_covariance(**dict(arguments, prior_width=0.0)),
        covariance,
    )

    with pytest.raises(ValueError, match="prior_width = -0.4"):
        compiled.lensing_counterterm_covariance(**dict(arguments, prior_width=-0.4))
    with pytest.raises(ValueError, match="square matrix"):
        compiled.lensing_counterterm_covariance(
            **dict(arguments, covariance=covariance[:4]),
        )
    with pytest.raises(ValueError, match="one column per entry of rows"):
        compiled.lensing_counterterm_covariance(
            **dict(arguments, templates=templates[:, :2]),
        )
    # rows + (0, 0, 1) names row 5 of a 5-row matrix; (3, 1, 3) repeats one
    shifted_last = rows.copy()
    shifted_last[2] = 5
    repeated = rows.copy()
    repeated[2] = 3
    with pytest.raises(ValueError, match=r"entry 2 is 5"):
        compiled.lensing_counterterm_covariance(
            **dict(arguments, rows=shifted_last),
        )
    with pytest.raises(ValueError, match=r"entry 2 is 3"):
        compiled.lensing_counterterm_covariance(
            **dict(arguments, rows=repeated),
        )
    broken = templates.copy()
    broken[1, 0] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        compiled.lensing_counterterm_covariance(**dict(arguments, templates=broken))


def test_refusals(compiled):
    """Each wrong input is refused with a message that names it."""
    with pytest.raises(ValueError, match="cutoff = 0"):
        compiled.init_lensing_counterterms(
            cutoff=0.0,
            chi_star=600.0,
            dlnchi=0.4,
            dlnell=0.06,
            nmu=64,
            lmax=LMAX,
        )
    with pytest.raises(ValueError, match="nmu = 63"):
        compiled.init_lensing_counterterms(
            cutoff=1.0,
            chi_star=600.0,
            dlnchi=0.4,
            dlnell=0.06,
            nmu=63,
            lmax=LMAX,
        )
    compiled.init_lensing_counterterms(
        cutoff=0.3,
        chi_star=600.0,
        dlnchi=0.4,
        dlnell=0.1,
        nmu=64,
        lmax=LMAX,
    )
    model, radial = toy_model(compiled)
    weights = np.zeros((1, 4, 1))
    # one row of the source bins (0, 0, 1), and one that names a bin (2)
    # the two-bin model does not hold
    one_row = np.zeros((1, 3), dtype=np.int32)
    one_row[0, 2] = 1
    missing_bin = one_row.copy()
    missing_bin[0, 2] = 2
    arguments = {
        "plan": RecordingPlan(values=np.zeros((1, 1))),
        "weights_real": weights,
        "weights_imag": weights,
        "ell": ELL,
        "lmax": LMAX,
        "model": model,
        "ia": lensing_record(),
        "bins": one_row,
        "filters": np.full(
            shape=(1, 3),
            fill_value=2.0e-3,
        ),
        "calibration": np.zeros(2),
        "part": "ir",
    }
    with pytest.raises(ValueError, match="part = 'infrared'"):
        compiled.lensing_counterterm_cut_rows(**dict(arguments, part="infrared"))
    with pytest.raises(ValueError, match="names source bin 2"):
        compiled.lensing_counterterm_cut_rows(
            **dict(arguments, bins=missing_bin),
        )
    feedback = dict(lensing_record(), fb=0.5)
    with pytest.raises(ValueError, match="baryonic feedback"):
        compiled.lensing_counterterm_cut_rows(**dict(arguments, ia=feedback))
    # a plan that returns the wrong number of values
    wrong = RecordingPlan(values=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="one Map3 value per unique radius"):
        compiled.lensing_counterterm_cut_rows(**dict(arguments, plan=wrong))

    # a Legendre degree other than the one given to the initializer
    with pytest.raises(ValueError, match=f"was called with lmax = {LMAX}"):
        compiled.lensing_counterterm_cut_rows(**dict(arguments, lmax=LMAX + 1))
    # too few angular nodes for the Legendre degree (nmu/2 = lmax = 8)
    with pytest.raises(ValueError, match="nmu above 16"):
        compiled.init_lensing_counterterms(
            cutoff=0.3,
            chi_star=600.0,
            dlnchi=0.4,
            dlnell=0.1,
            nmu=16,
            lmax=8,
        )

    # sources at the observer, where <1/chi> diverges
    redshift = np.linspace(
        start=0.0,
        stop=3.0,
        num=301,
    )
    constants = {
        "z": redshift,
        "chi": 3000.0 * redshift,
        "source_z": redshift,
        "sources": np.exp(-redshift)[None, :],
        "omega_m": 0.3,
    }
    with pytest.raises(ValueError, match="at the observer"):
        compiled.lensing_counterterm_kernel_constants(**constants)
    # a source grid that does not increase
    with pytest.raises(ValueError, match="source_z must be increasing"):
        compiled.lensing_counterterm_kernel_constants(
            **dict(constants, source_z=redshift[::-1].copy()),
        )

    table, distance, numbers = template_table()
    templates = {
        "plan": RecordingPlan(values=np.zeros((6, 1))),
        "weights_real": weights,
        "weights_imag": weights,
        "ell": ELL,
        "lmax": LMAX,
        "nfilter": 1,
        "table": table,
        "chi": distance,
    }
    shifted = dict(table, z=table["z"] + 0.01)
    with pytest.raises(ValueError, match="starts at z = 0.01"):
        compiled.lensing_counterterm_templates(**dict(templates, table=shifted))
    with pytest.raises(ValueError, match=r"chi\(z = 0\) = 0"):
        compiled.lensing_counterterm_templates(
            **dict(templates, chi=distance + 1.0),
        )


def example_info(options):
    """EXAMPLE_EVALUATE3 as a Cobaya input with extra likelihood options.

    Returns:
      (info, point): the input dictionary (no sampler) and the example's
      fiducial point.
    """
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE3.yaml"))
    point = dict(info["sampler"]["evaluate"]["override"])
    info.pop("sampler")
    info.pop("output")
    info["theory"]["camb"]["path"] = str(COCOA / "external_modules/code/CAMB")
    info["likelihood"][LIKELIHOOD].update(options)
    return info, point


def test_likelihood_switch():
    """The counterterm model of the Map3 rows through Cobaya.

    EXAMPLE_EVALUATE3 with lensing_counterterms on, no analytic
    marginalization, and two amplitudes sampled. The Map3 rows must be
    linear in each amplitude with the template rows of the shipped file as
    slopes (times the shear calibration of the point), and the xi rows must
    not move.

    At unit amplitudes the rows the file keeps must also agree with the
    standard Map3 rows of the same model and plan (map_engine) to within
    8 per cent, and not be identical to them. The validation study records
    a ratio between 0.94 and 1.00 on these rows, which is the template
    error the row mask allows plus the accuracy of the standard block. A
    wrong kernel constant, or a wrong sign of one of the three largest
    templates (each above the row itself), moves a row by far more; the
    signs of the small templates are pinned by the component tests.
    """
    from cobaya.model import get_model

    info, point = example_info(
        options={
            "lensing_counterterms": True,
            "lensing_counterterm_prior_width": 0.0,
        },
    )
    for name in ("DES_LCT_1", "DES_LCT_4"):
        info["params"][name] = {
            "prior": {
                "min": -5.0,
                "max": 5.0,
            },
        }
    saved = json.loads((PROJECT / "data" / COUNTERTERM_FILE).read_text())
    fiducial_rows = np.array(saved["fiducial_rows"])
    row_mask = np.array(saved["row_mask"])
    assert 0 < row_mask.sum() < row_mask.size

    vectors = {}
    with get_model(info_or_yaml_or_file=info) as model:
        likelihood = model.likelihood[LIKELIHOOD]
        for amplitudes in ((1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (1.0, -1.0)):
            model.logposterior(
                params_values=dict(
                    point,
                    DES_LCT_1=amplitudes[0],
                    DES_LCT_4=amplitudes[1],
                ),
                cached=False,
            )
            vectors[amplitudes] = np.array(likelihood.last_datavector, copy=True)
        # the standard Map3 rows at the last point (the amplitudes do not
        # enter them)
        standard = np.array(
            likelihood.map_engine.aperture_vector(
                model=likelihood.model,
                ia=likelihood.ia,
                calibration=likelihood.calibration,
            ),
            copy=True,
        )
        xi = np.array(likelihood.xi_indices, copy=True)
        map3 = np.array(likelihood.map_indices, copy=True)
        factor = np.prod(1.0 + likelihood.calibration[likelihood.map_bins], axis=1)

    base = vectors[(1.0, 1.0)]
    np.testing.assert_allclose(
        actual=vectors[(3.0, 1.0)][xi],
        desired=base[xi],
        rtol=1.0e-13,
    )
    scale = np.abs(base[map3])
    np.testing.assert_allclose(
        actual=(vectors[(2.0, 1.0)] - base)[map3] / scale,
        desired=factor * fiducial_rows[0] / scale,
        atol=1.0e-9,
    )
    np.testing.assert_allclose(
        actual=(vectors[(3.0, 1.0)] - base)[map3] / scale,
        desired=2.0 * factor * fiducial_rows[0] / scale,
        atol=1.0e-9,
    )
    np.testing.assert_allclose(
        actual=(vectors[(1.0, -1.0)] - base)[map3] / scale,
        desired=-2.0 * factor * fiducial_rows[3] / scale,
        atol=1.0e-9,
    )
    # the first template is a visible part of the kept rows
    assert 0.05 < np.max(np.abs(factor * fiducial_rows[0] / scale)[1 == row_mask])
    ratio = (base[map3] / standard)[1 == row_mask]
    assert 0.92 < ratio.min()
    assert 1.08 > ratio.max()
    assert 1.0e-3 < np.max(np.abs(ratio - 1.0))


def test_likelihood_row_cut_and_marginalization(tmp_path):
    """The file's row cut and the analytic marginalization.

    The likelihood is evaluated on copies of the case-3 dataset in a
    temporary folder. (1) Raising the data at a Map3 row the counterterm
    file cuts must not change the log-likelihood; raising it at a kept row
    must. (2) With lensing_counterterm_prior_width = w the log-likelihood
    must equal the Gaussian with covariance C + w^2 sum_k t_k t_k^T on the
    kept rows, computed here with NumPy from the same files, for w = 0 and
    w = 0.4.
    """
    import shutil

    from cobaya.model import get_model

    data = PROJECT / "data"
    for name in (
        "des_y3_joint3_sim.dataset",
        "des_y3_nla_synthetic.datavector",
        "des_y3_joint.cov",
        "des_y3_source.nz",
        COUNTERTERM_FILE,
    ):
        shutil.copy(
            src=data / name,
            dst=tmp_path / name,
        )
    saved = json.loads((data / COUNTERTERM_FILE).read_text())
    fiducial_rows = np.array(saved["fiducial_rows"])
    row_mask = np.array(saved["row_mask"])
    cut_row = int(np.flatnonzero(0 == row_mask)[0])
    kept_row = int(np.flatnonzero(1 == row_mask)[0])

    def evaluate(
        width,  # lensing_counterterm_prior_width
        shifted_row,  # Map3 row whose data value is doubled, or None
    ):
        """Return the log-likelihood ("loglike"), the model vector
        ("theory"), the data vector ("observed") and the Map3 indices
        ("map3") of one evaluation."""
        vector_path = tmp_path / "des_y3_nla_synthetic.datavector"
        shutil.copy(
            src=data / "des_y3_nla_synthetic.datavector",
            dst=vector_path,
        )
        info, point = example_info(
            options={
                "lensing_counterterms": True,
                "lensing_counterterm_prior_width": width,
                "path": str(tmp_path),
            },
        )
        original = np.loadtxt(vector_path)
        if shifted_row is not None:
            changed = original.copy()
            map_rows = np.flatnonzero(changed[:, 0] >= changed.shape[0] - row_mask.size)
            changed[map_rows[shifted_row], 1] *= 2.0
            np.savetxt(
                fname=vector_path,
                X=changed,
                fmt=["%d", "%.17e"],
            )
        with get_model(info_or_yaml_or_file=info) as model:
            loglike = float(
                model.loglikes(
                    params_values=point,
                    cached=False,
                )[0][0],
            )
            likelihood = model.likelihood[LIKELIHOOD]
            theory = np.array(likelihood.last_datavector, copy=True)
            map3 = np.array(likelihood.map_indices, copy=True)
        return {
            "loglike": loglike,
            "theory": theory,
            "observed": np.loadtxt(vector_path)[:, 1],
            "map3": map3,
        }

    reference = evaluate(width=0.0, shifted_row=None)
    plain = reference["loglike"]
    theory = reference["theory"]
    observed = reference["observed"]
    map3 = reference["map3"]
    cut = evaluate(width=0.0, shifted_row=cut_row)["loglike"]
    kept = evaluate(width=0.0, shifted_row=kept_row)["loglike"]
    assert cut == pytest.approx(plain, abs=1.0e-9)
    assert 1.0 < abs(kept - plain)

    entries = np.loadtxt(data / "des_y3_joint.cov")
    size = observed.size
    covariance = np.zeros((size, size))
    first = entries[:, 0].astype(int)
    second = entries[:, 1].astype(int)
    covariance[first, second] = entries[:, 2]
    covariance[second, first] = entries[:, 2]
    keep = np.ones(size, dtype=bool)
    keep[map3[0 == row_mask]] = False
    marginalized = evaluate(width=0.4, shifted_row=None)["loglike"]
    expected = {}
    for width in (0.0, 0.4):
        total = covariance.copy()
        for template in fiducial_rows:
            total[np.ix_(map3, map3)] += width**2 * np.outer(template, template)
        total = total[np.ix_(keep, keep)]
        residual = (observed - theory)[keep]
        sign, logdet = np.linalg.slogdet(2.0 * np.pi * total)
        assert 1.0 == sign
        expected[width] = -0.5 * residual @ np.linalg.solve(total, residual)
        expected[width] -= 0.5 * logdet
    assert plain == pytest.approx(expected[0.0], abs=1.0e-6)
    assert marginalized == pytest.approx(expected[0.4], abs=1.0e-6)
    assert 1.0e-3 < abs(expected[0.4] - expected[0.0])


def test_likelihood_refusals():
    """Configurations the counterterms do not support are refused."""
    from cobaya.model import get_model

    # a dataset with no lensing_counterterm_file key
    info, point = example_info(
        options={
            "lensing_counterterms": True,
            "data_file": "des_y3_xi3_sim.dataset",
        },
    )
    with pytest.raises(Exception, match="no lensing_counterterm_file key"):
        get_model(info_or_yaml_or_file=info)
    # together with a baryonic feedback option
    info, point = example_info(
        options={
            "lensing_counterterms": True,
            "external_baryon_suppression": True,
        },
    )
    with pytest.raises(Exception, match="baryonic feedback option"):
        get_model(info_or_yaml_or_file=info)
    # a transform that differs from the one that made the templates
    info, point = example_info(
        options={
            "lensing_counterterms": True,
            "phi_bins": 60,
        },
    )
    with pytest.raises(Exception, match="phi_bins"):
        get_model(info_or_yaml_or_file=info)
    # an amplitude away from 1 while the covariance already marginalizes it
    # (the default lensing_counterterm_prior_width); the run must stop, not
    # record a zero likelihood
    from cobaya.log import LoggedError

    info, point = example_info(
        options={
            "lensing_counterterms": True,
        },
    )
    info["params"]["DES_LCT_2"] = {
        "prior": {
            "min": -5.0,
            "max": 5.0,
        },
    }
    with get_model(info_or_yaml_or_file=info) as model:
        with pytest.raises(LoggedError, match="already marginalizes"):
            model.loglikes(
                params_values=dict(point, DES_LCT_2=1.3),
                cached=False,
            )
