#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_spline.h>
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/cosmo2D_wrapper.hpp"
namespace py = pybind11;
#include "cosmolike/3pcf/threepcf_interface.hpp"
#include "cosmolike/3pcf/physics_interface.hpp"
#include "cosmolike/3pcf/transform_interface.hpp"
// The analytic covariance code is optional, as in lsst_y1. The Makefile
// defines COSMOLIKE_NO_COVARIANCE when the user sets the Cocoa key
// IGNORE_COSMOLIKE_DES_3PCF_COVARIANCE; the covariance header and its
// Python functions are then left out of the build.
#ifndef COSMOLIKE_NO_COVARIANCE
#include "cosmolike/3pcf/covariance_interface.hpp"
#endif

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Velocity-shear intrinsic alignment in the E-mode shear power spectra
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// The two-point core (cosmo2D.c) evaluates TATT: the tidal field s_ij with
// amplitude C_1, the density-weighted tidal field (delta s)_ij with
// C_1delta = b_TA C_1, and the tidal-torquing field (s s)_ij with C_2. The
// Map3 model (cosmolike/3pcf/physics_3pcf.c) carries one more operator, the
// velocity shear
//
//   t_ij = (d_i d_j / nabla^2 - delta_ij / 3) (theta - delta),
//
// with theta the velocity divergence normalized to the density contrast
// delta at linear order, and amplitude C_t = ct C_1. The functions below add
// that operator to the two-point side, so one amplitude ct moves both
// statistics:
//
//   init_velocity_shear         numerical settings (called once, initialize)
//   velocity_shear_power_rows   the E-mode increment [row, ell] at a point
//   velocity_shear_spectra      the four loop spectra, for tests and plots
//
// t_ij vanishes at linear order (theta = delta there), so it enters the
// one-loop spectra only. With every spectrum built from the linear power at
// a = 1 and scaled by D(a)^4, as the core's ten TATT spectra are:
//
//   density x shape :  C_t X
//   shape x shape, E:  2 C_1 C_t X + 2 C_1delta C_t P_0EtE
//                      + 2 C_2 C_t P_E2tE + C_t^2 P_tEtE
//   shape x shape, B:  nothing (t_ij is a helicity-0 operator)
//
//   X      = -(4/7) D22 + X13
//   P_0EtE = -(1/7) T22 - (6/7) sqrt(2/3) M22
//   P_E2tE =  (2/21) T22 - (2/7) sqrt(2/3) M22
//   P_tEtE =  (8/49) T22
//
// D22, T22 and M22 are mode-coupling integrals of two linear spectra,
//
//   I[K](k) = int d^3q/(2 pi)^3 K(q, k-q) P_lin(q) P_lin(|k-q|),
//
// with c the cosine of the angle between q and k - q and the kernels
//
//   D22: F_2 (1 - c^2),
//        F_2 = 5/7 + (c/2)(q/|k-q| + |k-q|/q) + (2/7) c^2
//   T22: (1 - c^2)^2
//   M22: (1 - c^2) K_34,
//        K_34 = c (2 c (q^2 + |k-q|^2) + 3 q |k-q| + q |k-q| c^2)
//               / (sqrt(6) k^2)
//
// X13 = <delta^(1) t^(3)> is the propagator-type term,
// (P13_theta,theta - P13_delta,delta)/2:
//
//   X13 = k^2 P_lin(k)/(8 pi^2) int dln q  q P_lin(q) g(q/k)
//   g(r) = (2/21)(r^-2 - 11/3 - 11 r^2/3 + r^4)
//          - (1/21)(r^2 - 1)^4 r^-3 ln|(1 + r)/(1 - r)|
//
// P_0EtE, P_E2tE and P_tEtE equal the outputs of FAST-PT's IA_ct. X is not
// FAST-PT's P_0tE = -(8/7) D22 + 4 X13: the -(4/7) follows from the
// second-order kernel of t_ij, G_2 - F_2 = -(2/7)(1 - c^2), the same kernel
// that gives P_tEtE = (8/49) T22.
//
// Normalization. Every operator enters at unit weight in the convention of
// the core's TATT spectra (Blazek et al. 2019, FAST-PT): for a wavevector
// along x the E mode of a shape tensor T is T_xx - T_yy, so the linear term
// is C_1 delta and the tree-level density-density-E bispectrum of this term
// is 2 C_t (G_2 - F_2) P P = -(4/7) C_t (1 - c^2) P P, which is Eq. 62 of
// Gomes et al. (arXiv:2601.09133).
// The Map3 model builds its vertices with the same weights (ia_coefficients
// in the core's physics_3pcf.c: -4 C_t/5 for this term), so ct here and in
// the Map3 model's record is the sampled DES_CT_1.
//
// Signs. IA_A1_Z1 (IA.c) returns a positive amplitude for A_1 > 0 and the
// integrand applies the minus sign of C_1; IA_A2_Z1 leaves out the factor 5
// of C_2. With Ct_i = ct IA_A1_Z1 (positive, like C_1), the increment of the
// core's EE integrand (int_for_C_ss_tomo_limber_tatt_EE_core) is
//
//   - WS1 WK2 Ct1 X - WS2 WK1 Ct2 X
//   + WS1 WS2 ( (C11 Ct2 + C12 Ct1) X
//             + (C11 bta1 Ct2 + C12 bta2 Ct1) P_0EtE
//             - 5 (C21 Ct2 + C22 Ct1) P_E2tE
//             + Ct1 Ct2 P_tEtE ).
//
// Units are the core's: k in H0/c, P in (c/H0)^3, distances in c/H0.
// ---------------------------------------------------------------------------

// Output wavenumbers of the loop spectra [h/Mpc]; the spectra read as zero
// outside. (The core's TATT tables read as zero outside FPTIA.krange, a
// slightly wider interval.)
static const double VELOCITY_SHEAR_KMIN = 1.0e-4;
static const double VELOCITY_SHEAR_KMAX = 300.0;
// The loop integrals run over q from (first table k)/EXTEND to
// (last table k)*EXTEND; p_lin continues the table with power laws.
static const double VELOCITY_SHEAR_EXTEND = 30.0;
// The nk loop nodes are splined onto REFINE times as many intervals, a
// uniform ln k table read by linear interpolation at every (node, ell).
static const int VELOCITY_SHEAR_REFINE = 8;

// Numerical settings (init_velocity_shear) and the loop spectra of the
// current cosmology: fine[m] holds spectrum m at a = 1 on the uniform ln k
// grid lnk_min + i dlnk, k in H0/c; m = 0 X, 1 P_0EtE, 2 P_E2tE, 3 P_tEtE.
// random_cosmology is the cosmology.random value the spectra were built
// for; every cosmology setter draws a new one when its input changes.
static struct {
  int nk = 0;
  int nq = 0;
  int nmu = 0;
  int ready = 0;
  uint64_t random_cosmology = 0;
  double lnk_min = 0.0;
  double dlnk = 0.0;
  std::vector<double> fine[4];
} velocity_shear;

// ---------------------------------------------------------------------------
// Set the quadrature sizes of the velocity-shear loop integrals.
//
// Parameters:
//   nk  - output wavenumbers of the loop spectra, uniform in ln k between
//         VELOCITY_SHEAR_KMIN and VELOCITY_SHEAR_KMAX (at least 16)
//   nq  - radial nodes of the loop integrals, uniform in ln q (at least 32)
//   nmu - Gauss-Legendre nodes of the angular integral (at least 8)
// No count may exceed 65536 (the table sizes are computed with int).
//
// Cache invalidation: the loop spectra are rebuilt at the next
// velocity_shear_power_rows or velocity_shear_spectra call.
// ---------------------------------------------------------------------------
static void init_velocity_shear(
    const int nk,
    const int nq,
    const int nmu
  )
{
  if (nk < 16 || nq < 32 || nmu < 8 ||
      nk > 65536 || nq > 65536 || nmu > 65536) {
    throw py::value_error("init_velocity_shear: 16 <= nk <= 65536, "
      "32 <= nq <= 65536 and 8 <= nmu <= 65536 are required (got nk = " +
      std::to_string(nk) + ", nq = " + std::to_string(nq) + ", nmu = " +
      std::to_string(nmu) + ").");
  }
  velocity_shear.nk = nk;
  velocity_shear.nq = nq;
  velocity_shear.nmu = nmu;
  velocity_shear.ready = 0;
}

// ---------------------------------------------------------------------------
// Angular integral of the <delta^(1) t^(3)> kernel, r = q/k (g(r) above).
// The limits g -> -(256/315) r^2 (r -> 0) and
// g -> -256/315 + (256/735) r^-2 (r -> infinity) replace the expression
// where its terms cancel numerically.
// ---------------------------------------------------------------------------
static double velocity_shear_propagator_kernel(const double r)
{
  if (r < 2.0e-3) {
    return -(256.0/315.0)*r*r;
  }
  if (r > 80.0) {
    return -256.0/315.0 + (256.0/735.0)/(r*r);
  }
  const double x = (std::abs(r - 1.0) < 1.0e-12) ? 1.0 + 1.0e-12 : r;
  const double x2 = x*x;
  const double logarithm = std::log(std::abs((1.0 + x)/(1.0 - x)));
  const double difference = x2 - 1.0;
  const double fourth = difference*difference*difference*difference;
  return (2.0/21.0)*(1.0/x2 - 11.0/3.0 - 11.0*x2/3.0 + x2*x2)
         - (1.0/21.0)*fourth/(x2*x)*logarithm;
}

// ---------------------------------------------------------------------------
// Build the four loop spectra at a = 1 from the core's linear power
// (p_lin, the reader behind the core's own TATT spectra).
//
// Mode-coupling integrals. The integrand is symmetric under q <-> k - q, so
// the integral runs over the half q <= |k - q| and is doubled, which removes
// the point |k - q| -> 0:
//
//   I(k) = (1/(2 pi^2)) int dln q q^3 P(q)
//          int_{-1}^{mu_max} dmu K P(|k - q|),   mu_max = min(1, k/(2 q)),
//
// with mu the cosine between q and k. The radial rule is the trapezoid
// rule on nq nodes uniform in ln q; the angular rule is Gauss-Legendre with
// nmu nodes on [-1, mu_max], whose symmetric nodes cancel the O(k/q) pieces
// of F_2 at small q/k.
//
// Cache invalidation: rebuilt when cosmology.random changes or after
// init_velocity_shear. The core's setters draw a new cosmology.random
// whenever a table they receive differs from the installed one, so points
// that resend identical tables reuse the spectra. A run that installs a
// feedback-scaled nonlinear power after the gravity-only one
// (external_baryon_response) changes the installed table at every point
// and rebuilds at every point.
//
// Refuses: a call before the linear power is installed (set_cosmology).
// ---------------------------------------------------------------------------
static void velocity_shear_loop_spectra(void)
{
  if (1 == velocity_shear.ready &&
      velocity_shear.random_cosmology == cosmology.random) {
    return;
  }
  if (NULL == cosmology.lnPL) {
    throw py::value_error("velocity shear: the linear power is not "
      "installed; call set_cosmology first.");
  }
  const int nk = velocity_shear.nk;
  const int nq = velocity_shear.nq;
  const int nmu = velocity_shear.nmu;
  const double coverH0 = cosmology.coverH0;

  // radial nodes: the table range of the linear power, extended
  const double table_min = std::pow(10.0,
    cosmology.lnPL[0][cosmology.lnPL_nz]);
  const double table_max = std::pow(10.0,
    cosmology.lnPL[cosmology.lnPL_nk - 1][cosmology.lnPL_nz]);
  const double lnq_min = std::log(table_min*coverH0/VELOCITY_SHEAR_EXTEND);
  const double lnq_max = std::log(table_max*coverH0*VELOCITY_SHEAR_EXTEND);
  const double dlnq = (lnq_max - lnq_min)/(nq - 1);
  std::vector<double> q(nq), power_q(nq), weight_q(nq);
  for (int j=0; j<nq; j++) {
    q[j] = std::exp(lnq_min + j*dlnq);
    power_q[j] = p_lin(q[j], 1.0);
    weight_q[j] = (0 == j || nq - 1 == j) ? 0.5*dlnq : dlnq;
  }

  // angular nodes on [-1, 1]
  std::vector<double> x(nmu), weight_x(nmu);
  gsl_integration_glfixed_table* rule = gsl_integration_glfixed_table_alloc(nmu);
  for (int m=0; m<nmu; m++) {
    gsl_integration_glfixed_point(-1.0, 1.0, m, &x[m], &weight_x[m], rule);
  }
  gsl_integration_glfixed_table_free(rule);

  // output wavenumbers
  const double lnk_min = std::log(VELOCITY_SHEAR_KMIN*coverH0);
  const double lnk_max = std::log(VELOCITY_SHEAR_KMAX*coverH0);
  const double dlnk = (lnk_max - lnk_min)/(nk - 1);
  std::vector<double> lnk(nk);
  std::vector<double> coarse[4];
  for (int m=0; m<4; m++) {
    coarse[m].assign(nk, 0.0);
  }

  const double sqrt6 = std::sqrt(6.0);
  const double sqrt23 = std::sqrt(2.0/3.0);
  const double pi2 = M_PI*M_PI;
  #pragma omp parallel for schedule(dynamic)
  for (int i=0; i<nk; i++) {
    lnk[i] = lnk_min + i*dlnk;
    const double k = std::exp(lnk[i]);
    double d22 = 0.0, t22 = 0.0, m22 = 0.0, propagator = 0.0;
    for (int j=0; j<nq; j++) {
      const double r = q[j]/k;
      const double mu_max = std::min(1.0, 0.5/r);
      const double half = 0.5*(mu_max + 1.0);
      double sum_d = 0.0, sum_t = 0.0, sum_m = 0.0;
      for (int m=0; m<nmu; m++) {
        const double mu = -1.0 + half*(x[m] + 1.0);
        const double y = 1.0 + r*r - 2.0*r*mu;    // |k - q|^2/k^2
        const double root = std::sqrt(y);
        const double cosine = (mu - r)/root;
        const double sine2 = 1.0 - cosine*cosine;
        const double f2 = 5.0/7.0 + 0.5*cosine*(r/root + root/r)
                          + (2.0/7.0)*cosine*cosine;
        const double k34 = cosine*(2.0*cosine*(r*r + y) + 3.0*r*root
                                   + r*root*cosine*cosine)/sqrt6;
        const double other = p_lin(k*root, 1.0)*half*weight_x[m];
        sum_d += f2*sine2*other;
        sum_t += sine2*sine2*other;
        sum_m += sine2*k34*other;
      }
      const double radial = q[j]*q[j]*q[j]*power_q[j]*weight_q[j]/(2.0*pi2);
      d22 += radial*sum_d;
      t22 += radial*sum_t;
      m22 += radial*sum_m;
      propagator += q[j]*power_q[j]*weight_q[j]
                    *velocity_shear_propagator_kernel(r);
    }
    const double x13 = k*k*p_lin(k, 1.0)/(8.0*pi2)*propagator;
    coarse[0][i] = -(4.0/7.0)*d22 + x13;
    coarse[1][i] = -(1.0/7.0)*t22 - (6.0/7.0)*sqrt23*m22;
    coarse[2][i] = (2.0/21.0)*t22 - (2.0/7.0)*sqrt23*m22;
    coarse[3][i] = (8.0/49.0)*t22;
  }

  // cubic spline in ln k onto the fine read table
  const int nfine = (nk - 1)*VELOCITY_SHEAR_REFINE + 1;
  gsl_interp_accel* accel = gsl_interp_accel_alloc();
  gsl_spline* spline = gsl_spline_alloc(gsl_interp_cspline, nk);
  for (int m=0; m<4; m++) {
    gsl_spline_init(spline, lnk.data(), coarse[m].data(), nk);
    velocity_shear.fine[m].assign(nfine, 0.0);
    for (int i=0; i<nfine; i++) {
      const double node = std::min(lnk_min + i*dlnk/VELOCITY_SHEAR_REFINE,
                                   lnk[nk - 1]);
      velocity_shear.fine[m][i] = gsl_spline_eval(spline, node, accel);
    }
  }
  gsl_spline_free(spline);
  gsl_interp_accel_free(accel);
  velocity_shear.lnk_min = lnk_min;
  velocity_shear.dlnk = dlnk/VELOCITY_SHEAR_REFINE;
  velocity_shear.random_cosmology = cosmology.random;
  velocity_shear.ready = 1;
}

// ---------------------------------------------------------------------------
// The four loop spectra of the current cosmology at a = 1, on the table
// velocity_shear_power_rows reads. Tests compare them with independent
// calculations and notebooks plot them; the likelihood does not call this.
//
// Returns:
//   dictionary: "k" [h/Mpc] and "X", "P_0EtE", "P_E2tE", "P_tEtE"
//   [(Mpc/h)^3], each of length (nk - 1) VELOCITY_SHEAR_REFINE + 1
//
// Refuses: a call before init_velocity_shear or before the linear power
// is installed.
// ---------------------------------------------------------------------------
static py::dict velocity_shear_spectra(void)
{
  if (velocity_shear.nk <= 0) {
    throw py::value_error("velocity_shear_spectra: call "
      "init_velocity_shear first.");
  }
  velocity_shear_loop_spectra();
  const int nfine = (int) velocity_shear.fine[0].size();
  const double coverH0 = cosmology.coverH0;
  const char* names[4] = {"X", "P_0EtE", "P_E2tE", "P_tEtE"};
  py::dict result;
  py::array_t<double> k(nfine);
  for (int i=0; i<nfine; i++) {
    k.mutable_data()[i] = std::exp(velocity_shear.lnk_min
                                   + i*velocity_shear.dlnk)/coverH0;
  }
  result["k"] = k;
  for (int m=0; m<4; m++) {
    py::array_t<double> values(nfine);
    for (int i=0; i<nfine; i++) {
      values.mutable_data()[i] = velocity_shear.fine[m][i]
                                 *coverH0*coverH0*coverH0;
    }
    result[names[m]] = values;
  }
  return result;
}

// ---------------------------------------------------------------------------
// E-mode shear power added by the velocity-shear operator, for the
// requested source-bin pairs: the Limber integral of the increment written
// at the top of this block, on the quadrature of the core's shear spectra
// (C_ss_tomo_limber_nointerp_ells): the same Gauss-Legendre nodes in the
// scale factor between the far edge of the shifted source sample and
// z = max(first table redshift, 1e-6), the same kernels W_kappa and
// W_source, the same amplitudes IA_A1_Z1, IA_A2_Z1 and IA_BTA_Z1, the
// Limber wavenumber k = (ell + 1/2)/chi and the curved-sky factor
// ell (ell-1) (ell+1) (ell+2)/(ell + 1/2)^4. The likelihood adds the result
// to the E-mode rows of shear_power_rows before the xi transform. The
// B-mode rows receive nothing.
//
// Call it after the cosmology, the source sample and set_nuisance_ia are
// in place, as shear_power_rows is.
//
// Parameters:
//   ell  - multipoles [nell] (need not be integers)
//   bins - source-bin pairs [row, 2]; (i, j) and (j, i) give the same row
//   ct   - velocity-shear amplitude: C_t(z) = ct C_1(z)
//
// Returns:
//   Delta C_ell^E [row, nell]; zeros when ct = 0
//
// Refuses: a call before init_velocity_shear; an IA model other than TATT
// (NLA is TATT with A_2 = b_TA = 0 in this project); the halo-model IA
// branch, which replaces the TATT integrand; a non-finite ct; a pair table
// not shaped [row, 2] or a bin outside the current source sample; a
// multipole that is not finite or not above -1/2; a nonzero ct before the
// linear power is installed.
// ---------------------------------------------------------------------------
static py::array_t<double> velocity_shear_power_rows(
    const py::array_t<double, py::array::c_style|py::array::forcecast>& ell,
    const py::array_t<int, py::array::c_style|py::array::forcecast>& bins,
    const double ct
  )
{
  if (velocity_shear.nk <= 0) {
    throw py::value_error("velocity_shear_power_rows: call "
      "init_velocity_shear first.");
  }
  if (ell.ndim() != 1 || ell.shape(0) == 0) {
    throw py::value_error("velocity_shear_power_rows: ell must be a "
      "nonempty one-dimensional array.");
  }
  if (bins.ndim() != 2 || bins.shape(1) != 2 || bins.shape(0) == 0) {
    throw py::value_error("velocity_shear_power_rows: shear pairs require "
      "a nonempty [row,2] array.");
  }
  if (!std::isfinite(ct)) {
    throw py::value_error("velocity_shear_power_rows: ct must be finite.");
  }
  if (IA_MODEL_TATT != nuisance.IA_MODEL) {
    throw py::value_error("velocity_shear_power_rows: the velocity-shear "
      "term extends TATT; select ia_model = 1 in init_IA.");
  }
  if (1 == get_include_halo_IA()) {
    throw py::value_error("velocity_shear_power_rows: the halo-model IA "
      "branch replaces the TATT integrand; set include_halo_IA = 0.");
  }
  const int nrow = (int) bins.shape(0);
  const int nell = (int) ell.shape(0);
  const int nbin = redshift.shear_nbin;
  for (int row=0; row<nrow; row++) {
    const int first = bins.data()[2*row];
    const int second = bins.data()[2*row + 1];
    if (first < 0 || first >= nbin || second < 0 || second >= nbin) {
      throw py::value_error("velocity_shear_power_rows: requested shear "
        "bin is outside the current sample.");
    }
  }
  for (int i=0; i<nell; i++) {
    if (!std::isfinite(ell.data()[i]) || ell.data()[i] <= -0.5) {
      throw py::value_error("velocity_shear_power_rows: every ell must be "
        "finite and larger than -1/2.");
    }
  }
  py::array_t<double> result({nrow, nell});
  std::fill_n(result.mutable_data(), (size_t) nrow*nell, 0.0);
  if (0.0 == ct) {
    return result;
  }

  velocity_shear_loop_spectra();

  // ---------------------------------------------------------------------
  // Quadrature nodes of the core's shear spectra: the order of the
  // integration_accuracy ladder times integration_accuracy_ss.
  // ---------------------------------------------------------------------
  const int hdi = std::abs(Ntable.high_def_integration);
  const int szint = (0 == hdi) ? 96 :
                    (1 == hdi) ? 128 :
                    (2 == hdi) ? 256 :
                    (3 == hdi) ? 512 :
                    (4 == hdi) ? 1024 :
                    (5 == hdi) ? 2048 :
                    (6 == hdi) ? 4096 : 8192;
  gsl_integration_glfixed_table* w = malloc_gslint_glfixed_scaled(szint,
    Ntable.integration_accuracy_ss, 1, "integration_accuracy_ss");
  const int npts = (int) w->n;
  const double amin = 1.0/(zmax_source_photoz() + 1.0);
  const double amax = 1.0/(1.0 +
    fmax(redshift.shear_zdist_zall[RANGE_MIN], 1.0e-6));

  // ---------------------------------------------------------------------
  // Per node, single-threaded (the kernel functions build their static
  // tables on first use): measure[p] = weight * dchi/da / chi^2 * D^4,
  // ln chi, and per bin W_kappa, W_source, C_1, C_2 and b_TA.
  // ---------------------------------------------------------------------
  std::vector<double> measure(npts), lnchi(npts);
  std::vector<double> WK(nbin*npts), WS(nbin*npts);
  std::vector<double> C1(nbin*npts), C2(nbin*npts), BTA(nbin*npts);
  for (int p=0; p<npts; p++) {
    double a, weight;
    gsl_integration_glfixed_point(amin, amax, p, &a, &weight, w);
    const struct chis chidchi = chi_all(a);
    const double fK = chidchi.chi;
    const double growth = growfac(a);
    const double hoh0 = hoverh0v2(a, chidchi.dchida);
    measure[p] = weight*chidchi.dchida/(fK*fK)*growth*growth*growth*growth;
    lnchi[p] = std::log(fK);
    for (int b=0; b<nbin; b++) {
      WK[b*npts + p] = W_kappa(a, fK, b);
      WS[b*npts + p] = W_source(a, b, hoh0);
      C1[b*npts + p] = IA_A1_Z1(a, growth, b);
      C2[b*npts + p] = IA_A2_Z1(a, growth, b);
      BTA[b*npts + p] = IA_BTA_Z1(a, growth, b);
    }
  }
  gsl_integration_glfixed_table_free(w);

  // ---------------------------------------------------------------------
  // Radial coefficients of the four spectra, once per unordered bin pair
  // (pair[row] names the pair of each requested row).
  // ---------------------------------------------------------------------
  std::vector<int> slot(nbin*nbin, -1);
  std::vector<int> pair(nrow);
  std::vector<double> coefficient;
  int npair = 0;
  for (int row=0; row<nrow; row++) {
    const int n1 = std::min(bins.data()[2*row], bins.data()[2*row + 1]);
    const int n2 = std::max(bins.data()[2*row], bins.data()[2*row + 1]);
    if (slot[n1*nbin + n2] >= 0) {
      pair[row] = slot[n1*nbin + n2];
      continue;
    }
    slot[n1*nbin + n2] = npair;
    pair[row] = npair;
    coefficient.resize((size_t) (npair + 1)*4*npts);
    double* weight = coefficient.data() + (size_t) npair*4*npts;
    npair++;
    for (int p=0; p<npts; p++) {
      const double WK1 = WK[n1*npts + p], WK2 = WK[n2*npts + p];
      const double WS1 = WS[n1*npts + p], WS2 = WS[n2*npts + p];
      const double C11 = C1[n1*npts + p], C12 = C1[n2*npts + p];
      const double C21 = C2[n1*npts + p], C22 = C2[n2*npts + p];
      const double bta1 = BTA[n1*npts + p], bta2 = BTA[n2*npts + p];
      const double Ct1 = ct*C11, Ct2 = ct*C12;
      weight[0*npts + p] = measure[p]*(-WS1*WK2*Ct1 - WS2*WK1*Ct2
                             + WS1*WS2*(C11*Ct2 + C12*Ct1));
      weight[1*npts + p] = measure[p]*WS1*WS2*(C11*bta1*Ct2 + C12*bta2*Ct1);
      weight[2*npts + p] = -5.0*measure[p]*WS1*WS2*(C21*Ct2 + C22*Ct1);
      weight[3*npts + p] = measure[p]*WS1*WS2*Ct1*Ct2;
    }
  }

  // ---------------------------------------------------------------------
  // Limber sums. Per multipole: the four spectra at the Limber wavenumber
  // of every node (linear interpolation on the fine ln k table, zero
  // outside it), then one sum per bin pair. Each multipole is computed by
  // one thread with fixed summation order, so the result does not depend
  // on the thread count.
  // ---------------------------------------------------------------------
  const int nfine = (int) velocity_shear.fine[0].size();
  const double lnk_min = velocity_shear.lnk_min;
  const double dlnk = velocity_shear.dlnk;
  const double lnk_max = lnk_min + (nfine - 1)*dlnk;
  std::vector<double> sums((size_t) npair*nell);
  #pragma omp parallel
  {
    std::vector<double> value((size_t) 4*npts);
    #pragma omp for schedule(static)
    for (int i=0; i<nell; i++) {
      const double l = ell.data()[i];
      const double x = l + 0.5;
      const double lnell = std::log(x);
      const double prefactor = l*(l - 1.0)*(l + 1.0)*(l + 2.0)/(x*x*x*x);
      for (int p=0; p<npts; p++) {
        const double lnk = lnell - lnchi[p];
        if (lnk < lnk_min || lnk > lnk_max) {
          for (int m=0; m<4; m++) {
            value[m*npts + p] = 0.0;
          }
          continue;
        }
        const double position = (lnk - lnk_min)/dlnk;
        const int index = std::min((int) position, nfine - 2);
        const double fraction = position - index;
        for (int m=0; m<4; m++) {
          const double* table = velocity_shear.fine[m].data();
          value[m*npts + p] =
            table[index] + fraction*(table[index + 1] - table[index]);
        }
      }
      for (int n=0; n<npair; n++) {
        const double* weight = coefficient.data() + (size_t) n*4*npts;
        double sum = 0.0;
        for (int j=0; j<4*npts; j++) {
          sum += weight[j]*value[j];
        }
        sums[(size_t) n*nell + i] = prefactor*sum;
      }
    }
  }
  for (int row=0; row<nrow; row++) {
    const double* source = sums.data() + (size_t) pair[row]*nell;
    std::copy(source, source + nell, result.mutable_data() + (size_t) row*nell);
  }
  return result;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Lensing counterterms for the Map3 rows
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// The Map3 rows integrate the matter bispectrum B along the line of sight
// (Limber, flat sky). Let kappa_a(chi) be the kernel of source bin a divided
// by chi (1 + z): the lensing efficiency plus C_1 times the source density
// (physics_nla_kernel_3pcf of the core). The projected bispectrum of the
// bins (a, b, c) at the multipole triangle (l1, l2, l3) is
//
//   b_abc(l1, l2, l3) = int dln chi kappa_a kappa_b kappa_c (1 + z)^3
//                       B(l1/chi, l2/chi, l3/chi; z(chi)).
//
// The method (DeRose & Chen, arXiv:2510.18981, for shear power spectra;
// the third-order form is written here) trusts the model of B only below a
// wavenumber cutoff Lambda [h/Mpc] and splits B by triangle:
//
//   IR part: all three sides <= Lambda, predicted by the model
//   UV part: at least one side > Lambda, absorbed by nuisance terms
//
// A triangle with longest multipole l_c has a side above Lambda only at
// chi < l_c/Lambda. The IR part is therefore the integral above started at
// chi = l_c/Lambda, and the UV part comes from nearby lenses. At a distance
// with no source of bin a in front of the lens, the lensing efficiency is
// a straight line in chi,
//
//   kappa_a(chi) = A (1 - m_a chi),   A = (3/2) Omega_m (H0/c)^2,
//   m_a = <1/chi>_a, the mean inverse distance of the sources of bin a.
//
// With the Taylor series (1 + z)^3 B = sum_o chi^o b_o(k1, k2, k3) at
// chi = 0, the product of three kernels is a cubic in chi whose
// coefficients are the elementary symmetric polynomials e_n of
// (m_a, m_b, m_c): e_0 = 1, e_1 = m_a + m_b + m_c,
// e_2 = m_a m_b + m_a m_c + m_b m_c. The UV part becomes
//
//   b_UV,abc ~= A^3 sum_k (-1)^n_k e_n_k(m_a, m_b, m_c) t_k(l1, l2, l3),
//   t_k = int_{chi < min(l_c/Lambda, chi*)} dln chi chi^p_k b_o_k(l/chi),
//   n_k = p_k - o_k.
//
// The templates t_k hold no kernel and no bin index. chi* [Mpc/h] is the
// largest lens distance the expansion is used at. The six templates are
// (p, o) = (0,0), (1,0), (1,1), (2,0), (2,1), (2,2): every term of the
// orders N = p + 3 = 3, 4 and 5 of the expansion.
//
// Every part goes through the measurement's own route. Its Legendre
// coefficients in mu, the cosine between the first two legs
// (l3^2 = l1^2 + l2^2 - 2 l1 l2 mu),
//
//   b_L(l1, l2) = (2L + 1)/2 int dmu P_L(mu) b(l1, l2, l3),
//
// are computed on the multipole grid of the likelihood's transform plan and
// handed to its aperture_from_multipoles, which turns them into the
// three-point function on the measured side bins and then into Map3. The
// sharp cut depends on l3, so it is applied before the Legendre integral.
//
//   init_lensing_counterterms            settings (called once, initialize)
//   lensing_counterterm_cut_rows         Map3 rows of the IR, UV or full
//                                        integral at a point
//   lensing_counterterm_templates        the six templates as Map3 [6, radius]
//   lensing_counterterm_kernel_constants A and m_a
//   lensing_counterterm_template_rows    A^3 (-1)^n e_n T_k per data row
//   lensing_counterterm_covariance       covariance with the amplitudes
//                                        marginalized analytically
//
// The model of a Map3 row with the method on is
//
//   IR row + sum_k c_k A^3 (-1)^n_k e_n_k T_k,
//
// with c_k nuisance amplitudes equal to 1 when the gravity-only B that
// built the templates is right.
//
// Units: k in h/Mpc, chi in Mpc/h, B in (Mpc/h)^6, angles in radians.
// ---------------------------------------------------------------------------

// Largest wavenumber [h/Mpc] of the UV integrals: a triangle with longest
// multipole l_c is integrated from chi = l_c/LCT_KMAX.
static const double LCT_KMAX = 1000.0;
// Nodes of the uniform-in-chi tables of z(chi) and kappa_a(chi), read by
// linear interpolation at every line-of-sight node.
static const int LCT_KERNEL_NODES = 8192;
// Largest number of source bins (stack scratch of the line-of-sight loop).
static const int LCT_MAX_BINS = 32;
// Degree of the polynomial in chi fitted to (1 + z)^3 B(z)/B(0) on the
// low-redshift table; its linear and quadratic coefficients give b_1, b_2.
static const int LCT_FIT_DEGREE = 6;
// The six templates: powers p of chi and Taylor orders o of B.
static const int LCT_NTEMPLATE = 6;
static const int LCT_TEMPLATE_P[LCT_NTEMPLATE] = {0, 1, 1, 2, 2, 2};
static const int LCT_TEMPLATE_O[LCT_NTEMPLATE] = {0, 0, 1, 0, 1, 2};
// Line-of-sight rule: Gauss-Legendre nodes and weights on [-1, 1] of each
// panel in ln chi.
static const int LCT_LOS_NODES = 4;
static const double LCT_LOS_X[LCT_LOS_NODES] = {
  -0.8611363115940526, -0.3399810435848563,
  0.3399810435848563, 0.8611363115940526
};
static const double LCT_LOS_W[LCT_LOS_NODES] = {
  0.3478548451374538, 0.6521451548625461,
  0.6521451548625461, 0.3478548451374538
};
// Speed of light [km/s] of the core's lensing prefactor
// (prepare_radial in cosmolike/3pcf/physics_3pcf.c), so A here equals the
// chi -> 0 limit of the core's lensing efficiency.
static const double LCT_LIGHT_SPEED = 299792.0;

// Settings (init_lensing_counterterms). cutoff = 0 marks "not initialized".
static struct {
  double cutoff = 0.0;
  double chi_star = 0.0;
  double dlnchi = 0.0;
  double dlnell = 0.0;
  int nmu = 0;
  int lmax = 0;
} lensing_counterterms;

// ---------------------------------------------------------------------------
// Set the cutoff and the quadrature sizes of the lensing counterterms.
//
// Parameters:
//   cutoff   - Lambda [h/Mpc]: triangles with every side at or below it
//              form the IR part (0 < cutoff < LCT_KMAX)
//   chi_star - largest lens distance [Mpc/h] of the template integrals
//   dlnchi   - largest panel width in ln chi of the line-of-sight rule;
//              each integral uses the smallest whole number of equal
//              panels that covers its range, with LCT_LOS_NODES
//              Gauss-Legendre nodes per panel (1e-3 <= dlnchi <= 2)
//   dlnell   - largest step in ln ell of the coarse multipole grid the
//              Legendre coefficients are computed on; they are then
//              interpolated onto the plan's multipole grid
//              (1e-3 <= dlnell <= 0.5)
//   nmu      - twice the Gauss-Legendre nodes of each panel of the Legendre
//              integral in mu (even, 16 <= nmu <= 4096, nmu/2 > lmax)
//   lmax     - Legendre degree of the transform plan the row and template
//              functions will be called with (0 <= lmax <= 1024)
// ---------------------------------------------------------------------------
static void init_lensing_counterterms(
    const double cutoff,
    const double chi_star,
    const double dlnchi,
    const double dlnell,
    const int nmu,
    const int lmax
  )
{
  if (!std::isfinite(cutoff) || cutoff <= 0.0 || cutoff >= LCT_KMAX) {
    throw py::value_error("init_lensing_counterterms: cutoff = " +
      std::to_string(cutoff) + " h/Mpc; a finite value above 0 and below " +
      std::to_string(LCT_KMAX) + " is required.");
  }
  if (!std::isfinite(chi_star) || chi_star <= 0.0) {
    throw py::value_error("init_lensing_counterterms: chi_star = " +
      std::to_string(chi_star) + " Mpc/h; a finite positive distance is "
      "required.");
  }
  if (!std::isfinite(dlnchi) || dlnchi < 1.0e-3 || dlnchi > 2.0) {
    throw py::value_error("init_lensing_counterterms: dlnchi = " +
      std::to_string(dlnchi) + "; 1e-3 <= dlnchi <= 2 is required.");
  }
  if (!std::isfinite(dlnell) || dlnell < 1.0e-3 || dlnell > 0.5) {
    throw py::value_error("init_lensing_counterterms: dlnell = " +
      std::to_string(dlnell) + "; 1e-3 <= dlnell <= 0.5 is required.");
  }
  if (nmu < 16 || nmu > 4096 || 0 != nmu % 2) {
    throw py::value_error("init_lensing_counterterms: nmu = " +
      std::to_string(nmu) + "; an even count with 16 <= nmu <= 4096 is "
      "required (panels of nmu/2 nodes).");
  }
  if (lmax < 0 || lmax > 1024) {
    throw py::value_error("init_lensing_counterterms: lmax = " +
      std::to_string(lmax) + "; the Legendre degree of the transform plan "
      "(0 <= lmax <= 1024) is required.");
  }
  if (nmu/2 <= lmax) {
    throw py::value_error("init_lensing_counterterms: nmu = " +
      std::to_string(nmu) + " gives " + std::to_string(nmu/2) +
      " nodes per panel of the Legendre integral, too few for lmax = " +
      std::to_string(lmax) + ". Set lensing_counterterm_nmu above " +
      std::to_string(2*lmax) + ".");
  }
  lensing_counterterms.lmax = lmax;
  lensing_counterterms.cutoff = cutoff;
  lensing_counterterms.chi_star = chi_star;
  lensing_counterterms.dlnchi = dlnchi;
  lensing_counterterms.dlnell = dlnell;
  lensing_counterterms.nmu = nmu;
}

// ---------------------------------------------------------------------------
// Legendre coefficients in mu of ncomp projected bispectra, for every pair
// of the nactive multipoles of the coarse grid ell.
//
// The integrand callable fills value[ncomp] with the projected bispectra
// of one triangle (l1, l2, l3) and returns false when all of them vanish.
// The projected bispectra are symmetric under the exchange of two legs, so
// only the pairs l2 <= l1 are computed. A triangle's longest side is l3
// when mu < l2/(2 l1) and l1 otherwise; the sharp limits of the
// line-of-sight integrals depend on the longest side, so the integrand has
// a kink at mu = l2/(2 l1). A second kink sits where the longest side l3
// equals `kink`, the multipole at which a line-of-sight limit switches
// (Lambda chi_max for the cut rows, Lambda chi* for the templates). The mu
// integral is split at both into Gauss-Legendre panels of nmu/2 nodes: two
// panels, or three when l3 = kink falls inside the range where l3 is the
// longest side. kink <= 0 means no second kink.
//
// Returns: packed coefficients [ncomp][lmax + 1][pair], with
// pair = i (i + 1)/2 + j for multipole indices j <= i < nactive. One thread
// computes each pair with a fixed summation order, so the result does not
// depend on the thread count.
// ---------------------------------------------------------------------------
template <typename Integrand>
static std::vector<double> lct_multipoles(
    const double* ell,
    const int nactive,
    const int lmax,
    const int ncomp,
    const int nmu,
    const double kink,
    const Integrand& integrand
  )
{
  const int half = nmu/2;
  std::vector<double> x(half), weight(half);
  gsl_integration_glfixed_table* rule = gsl_integration_glfixed_table_alloc(half);
  for (int m=0; m<half; m++) {
    gsl_integration_glfixed_point(-1.0, 1.0, m, &x[m], &weight[m], rule);
  }
  gsl_integration_glfixed_table_free(rule);

  const int norder = lmax + 1;
  const size_t npair = (size_t) nactive*(nactive + 1)/2;
  std::vector<double> store((size_t) ncomp*norder*npair, 0.0);
  #pragma omp parallel
  {
    std::vector<double> value(ncomp), sum((size_t) ncomp*norder);
    #pragma omp for schedule(dynamic, 1)
    for (int i=0; i<nactive; i++) {
      for (int j=0; j<=i; j++) {
        const double l1 = ell[i];
        const double l2 = ell[j];
        const double difference = l1 - l2;
        const double split = 0.5*l2/l1;
        // panel edges in mu: -1, the second kink when it lies below the
        // split (l3 falls with mu and is the longest side there), the
        // split, and 1
        double edge[4];
        int nedge = 0;
        edge[nedge++] = -1.0;
        if (kink > 0.0) {
          const double mu_kink = (l1*l1 + l2*l2 - kink*kink)/(2.0*l1*l2);
          if (mu_kink > -1.0 && mu_kink < split) {
            edge[nedge++] = mu_kink;
          }
        }
        edge[nedge++] = split;
        edge[nedge++] = 1.0;
        std::fill(sum.begin(), sum.end(), 0.0);
        for (int panel=0; panel<nedge-1; panel++) {
          const double lower = edge[panel];
          const double upper = edge[panel + 1];
          const double scale = 0.5*(upper - lower);
          for (int m=0; m<half; m++) {
            const double mu = lower + scale*(x[m] + 1.0);
            const double l3 = std::sqrt(difference*difference
                                        + 2.0*l1*l2*(1.0 - mu));
            if (!integrand(l1, l2, l3, value.data())) {
              continue;
            }
            // (L + 1/2) w P_L(mu), with the three-term recurrence of P_L
            double previous = 1.0;
            double current = mu;
            const double measure = scale*weight[m];
            for (int c=0; c<ncomp; c++) {
              sum[(size_t) c*norder] += 0.5*measure*value[c];
            }
            for (int order=1; order<=lmax; order++) {
              const double factor = (order + 0.5)*measure*current;
              for (int c=0; c<ncomp; c++) {
                sum[(size_t) c*norder + order] += factor*value[c];
              }
              const double next = ((2.0*order + 1.0)*mu*current
                                   - order*previous)/(order + 1.0);
              previous = current;
              current = next;
            }
          }
        }
        const size_t pair = (size_t) i*(i + 1)/2 + j;
        for (int c=0; c<ncomp; c++) {
          for (int order=0; order<=lmax; order++) {
            store[((size_t) c*norder + order)*npair + pair] =
              sum[(size_t) c*norder + order];
          }
        }
      }
    }
  }
  return store;
}

// ---------------------------------------------------------------------------
// The coarse multipole grid of the Legendre coefficients: the smallest
// number of nodes, uniform in ln ell from first to last, whose step does
// not exceed dlnell (at least 4 nodes, the support of the cubic read).
// ---------------------------------------------------------------------------
static std::vector<double> lct_coarse_grid(
    const double first,
    const double last,
    const double dlnell
  )
{
  const double range = std::log(last/first);
  const int count = std::max(4, (int) std::ceil(range/dlnell) + 1);
  std::vector<double> coarse(count);
  for (int i=0; i<count; i++) {
    coarse[i] = first*std::exp(range*i/(count - 1));
  }
  coarse[count - 1] = last;
  return coarse;
}

// ---------------------------------------------------------------------------
// Map3 of each packed component through the likelihood's transform plan.
//
// Each component is interpolated from the coarse grid onto the first
// nactive multipoles of the plan, written as the symmetric array
// [lmax + 1, nell, nell] the plan reads (zero at the multipoles beyond
// nactive), and passed to the plan's aperture_from_multipoles with the
// plan's own finite-bin weights. The interpolation is the cubic Lagrange
// polynomial through the four nearest coarse nodes, in ln ell along each
// of the two multipole axes.
//
// Parameters:
//   ell     - multipole grid of the plan [nell]
//   nactive - plan multipoles that hold signal; the coarse grid spans
//             ell[0] to ell[nactive - 1]
//   coarse  - coarse grid of lct_coarse_grid
//   store   - packed coefficients of lct_multipoles on the coarse grid
//
// Returns: Map3 [ncomp][nfilter], one value per unique radius triplet of
// the plan.
//
// Refuses: a plan whose result does not hold nfilter values.
// ---------------------------------------------------------------------------
static std::vector<double> lct_aperture(
    const py::object& plan,
    const py::object& weights_real,
    const py::object& weights_imag,
    const double* ell,
    const int nell,
    const int nactive,
    const std::vector<double>& coarse,
    const int lmax,
    const int ncomp,
    const int nfilter,
    const std::vector<double>& store
  )
{
  const int norder = lmax + 1;
  const int ncoarse = (int) coarse.size();
  const size_t npair = (size_t) ncoarse*(ncoarse + 1)/2;
  const size_t plane = (size_t) nell*nell;

  // cubic Lagrange weights of every active plan multipole: the four coarse
  // nodes base[i] ... base[i] + 3 and their weights
  const double step = std::log(coarse[ncoarse - 1]/coarse[0])/(ncoarse - 1);
  std::vector<int> base(nactive);
  std::vector<double> lagrange((size_t) 4*nactive);
  for (int i=0; i<nactive; i++) {
    const double position = std::log(ell[i]/coarse[0])/step;
    base[i] = std::max(0, std::min((int) std::floor(position) - 1,
                                   ncoarse - 4));
    const double x = position - base[i];
    lagrange[(size_t) 4*i] = -(x - 1.0)*(x - 2.0)*(x - 3.0)/6.0;
    lagrange[(size_t) 4*i + 1] = x*(x - 2.0)*(x - 3.0)/2.0;
    lagrange[(size_t) 4*i + 2] = -x*(x - 1.0)*(x - 3.0)/2.0;
    lagrange[(size_t) 4*i + 3] = x*(x - 1.0)*(x - 2.0)/6.0;
  }

  py::array_t<double> buffer({norder, nell, nell});
  double* b_l = buffer.mutable_data();
  std::vector<double> square((size_t) ncoarse*ncoarse);
  std::vector<double> partial((size_t) nactive*ncoarse);
  std::vector<double> result((size_t) ncomp*nfilter);
  for (int c=0; c<ncomp; c++) {
    std::fill_n(b_l, (size_t) norder*plane, 0.0);
    for (int order=0; order<=lmax; order++) {
      // unpack the symmetric coarse coefficients
      const double* packed = store.data() + ((size_t) c*norder + order)*npair;
      for (int i=0; i<ncoarse; i++) {
        for (int j=0; j<=i; j++) {
          const double value = packed[(size_t) i*(i + 1)/2 + j];
          square[(size_t) i*ncoarse + j] = value;
          square[(size_t) j*ncoarse + i] = value;
        }
      }
      // first axis: plan multipole i, coarse multipole j
      #pragma omp parallel for schedule(static)
      for (int i=0; i<nactive; i++) {
        const double* weight = lagrange.data() + (size_t) 4*i;
        const double* source = square.data() + (size_t) base[i]*ncoarse;
        double* row = partial.data() + (size_t) i*ncoarse;
        for (int j=0; j<ncoarse; j++) {
          row[j] = weight[0]*source[j]
                   + weight[1]*source[ncoarse + j]
                   + weight[2]*source[2*ncoarse + j]
                   + weight[3]*source[3*ncoarse + j];
        }
      }
      // second axis: plan multipoles i and j
      double* target = b_l + (size_t) order*plane;
      #pragma omp parallel for schedule(static)
      for (int i=0; i<nactive; i++) {
        const double* row = partial.data() + (size_t) i*ncoarse;
        for (int j=0; j<nactive; j++) {
          const double* weight = lagrange.data() + (size_t) 4*j;
          const double* source = row + base[j];
          target[(size_t) i*nell + j] = weight[0]*source[0]
            + weight[1]*source[1] + weight[2]*source[2]
            + weight[3]*source[3];
        }
      }
    }
    const py::object values = plan.attr("aperture_from_multipoles")(
      buffer, weights_real, weights_imag);
    const auto map3 = py::array_t<double,
      py::array::c_style|py::array::forcecast>::ensure(values);
    if (!map3 || map3.size() != nfilter) {
      throw py::value_error("lensing counterterms: the transform plan did "
        "not return one Map3 value per unique radius triplet (" +
        std::to_string(nfilter) + " expected).");
    }
    std::copy(map3.data(), map3.data() + nfilter,
              result.data() + (size_t) c*nfilter);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Shared input checks of the row functions, and the row bookkeeping.
//
// Fills triplets with the unique source triplets (sorted bins, flattened
// [ntriplet, 3]), row_triplet with the triplet of every row, and row_filter
// with the unique radius triplet of every row. The radius triplets are
// numbered in order of first appearance, compared exactly, as the core's
// TransformPlan.for_aperture numbers them; the rows must therefore be the
// rows the plan was built with.
//
// Refuses: tables not shaped [row, 3] or of different lengths, a negative
// bin, a radius that is not finite and positive.
// ---------------------------------------------------------------------------
static void lct_row_tables(
    const std::string& caller,
    const py::array_t<int, py::array::c_style|py::array::forcecast>& bins,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& filters,
    std::vector<int>& triplets,
    std::vector<int>& row_triplet,
    std::vector<int>& row_filter,
    int& nfilter
  )
{
  if (bins.ndim() != 2 || bins.shape(1) != 3 || bins.shape(0) == 0 ||
      filters.ndim() != 2 || filters.shape(1) != 3 ||
      filters.shape(0) != bins.shape(0)) {
    throw py::value_error(caller + ": bins and filters must be nonempty "
      "[row, 3] arrays with one line per Map3 row.");
  }
  const int nrow = (int) bins.shape(0);
  std::vector<std::array<int,3>> unique_bins;
  std::vector<std::array<double,3>> unique_radii;
  row_triplet.assign(nrow, 0);
  row_filter.assign(nrow, 0);
  for (int row=0; row<nrow; row++) {
    std::array<int,3> triplet;
    std::array<double,3> radius;
    for (int leg=0; leg<3; leg++) {
      triplet[leg] = bins.data()[3*row + leg];
      radius[leg] = filters.data()[3*row + leg];
      if (triplet[leg] < 0 || !std::isfinite(radius[leg]) ||
          radius[leg] <= 0.0) {
        throw py::value_error(caller + ": row " + std::to_string(row) +
          " has a negative source bin or a radius that is not finite and "
          "positive.");
      }
    }
    std::sort(triplet.begin(), triplet.end());
    const auto t = std::find(unique_bins.begin(), unique_bins.end(), triplet);
    row_triplet[row] = (int) (t - unique_bins.begin());
    if (t == unique_bins.end()) {
      unique_bins.push_back(triplet);
    }
    const auto r = std::find(unique_radii.begin(), unique_radii.end(), radius);
    row_filter[row] = (int) (r - unique_radii.begin());
    if (r == unique_radii.end()) {
      unique_radii.push_back(radius);
    }
  }
  triplets.clear();
  for (const auto& triplet : unique_bins) {
    triplets.insert(triplets.end(), triplet.begin(), triplet.end());
  }
  nfilter = (int) unique_radii.size();
}

// ---------------------------------------------------------------------------
// Check the multipole grid handed to the row and template functions.
//
// Refuses: an array that is not one-dimensional with at least 4 nodes, or
// whose nodes are not finite, positive and strictly increasing; an lmax
// that is not the one given to init_lensing_counterterms (which checked
// it against the panels of nmu/2 nodes).
// ---------------------------------------------------------------------------
static void lct_check_ell(
    const std::string& caller,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& ell,
    const int lmax
  )
{
  if (ell.ndim() != 1 || ell.shape(0) < 4) {
    throw py::value_error(caller + ": ell must be the one-dimensional "
      "multipole grid of the transform plan (plan.ell).");
  }
  for (py::ssize_t i=0; i<ell.shape(0); i++) {
    const double node = ell.data()[i];
    if (!std::isfinite(node) || node <= 0.0 ||
        (i > 0 && node <= ell.data()[i - 1])) {
      throw py::value_error(caller + ": every ell must be finite, positive "
        "and larger than the node before it.");
    }
  }
  if (lmax != lensing_counterterms.lmax) {
    throw py::value_error(caller + ": lmax = " + std::to_string(lmax) +
      ", but init_lensing_counterterms was called with lmax = " +
      std::to_string(lensing_counterterms.lmax) + ". Pass the Legendre "
      "degree of the transform plan to both.");
  }
}

// ---------------------------------------------------------------------------
// Map3 rows of the matter bispectrum with a sharp wavenumber cut, through
// the measurement's transform.
//
// For every row (source triplet and radius triplet) the function integrates
// the projected bispectrum written at the top of this block over the part
// of the line of sight selected by part, with the cutoff Lambda of
// init_lensing_counterterms and l_c the longest side of each triangle:
//
//   "ir"  : chi from l_c/Lambda to the last line-of-sight node
//           (every side at or below Lambda)
//   "uv"  : chi from l_c/LCT_KMAX to l_c/Lambda (a side above Lambda)
//   "all" : chi from l_c/LCT_KMAX to the last line-of-sight node
//
// so that "ir" + "uv" = "all" up to quadrature error. The matter bispectrum
// is the model's supplied B (physics_matter_3pcf). The kernels are the
// model's combined lensing + NLA kernels at the intrinsic-alignment
// amplitudes of ia (physics_nla_kernel_3pcf); a1 = 0 gives pure lensing.
// Between the model's line-of-sight nodes z and kappa_a are linear in chi,
// and from the first node to the observer kappa_a runs linearly to the
// pure-lensing value A at chi = 0. The terms of the TATT expansion beyond
// NLA (a2, bta, ct) are not part of this integral.
//
// The line-of-sight rule is Gauss-Legendre in ln chi on equal panels
// between the two limits; the Legendre integral is that of lct_multipoles,
// on the coarse multipole grid of lct_coarse_grid.
//
// Parameters:
//   plan         - the likelihood's ci.production.TransformPlan
//   weights_real - plan.weights_real [filter, 4, triangle]
//   weights_imag - plan.weights_imag, same shape
//   ell          - plan.ell [nell]
//   lmax         - Legendre degree of the plan
//   model        - the Map3 physics model of the current point
//   ia           - the model's intrinsic-alignment record
//   bins         - source triplet of every row [row, 3], the plan's rows
//   filters      - aperture radii of every row [row, 3] in radians
//   calibration  - multiplicative shear calibration m_i per source bin;
//                  each row is multiplied by (1 + m_a)(1 + m_b)(1 + m_c)
//   part         - "ir", "uv" or "all"
//
// Returns:
//   Map3 [row]
//
// Refuses: a call before init_lensing_counterterms; an unknown part; a
// model with a pixel window or a record with baryonic feedback (the cut
// integral applies neither); a source bin outside the model or the
// calibration; more than LCT_MAX_BINS source bins; malformed arrays.
//
// The integral reads the model's bispectrum table from z = 0 (the standard
// Map3 block starts at the first line-of-sight node) and up to k =
// LCT_KMAX. With a table that does not cover that range and the boundary
// policy "error", the core ends the process (physics_matter_3pcf); the
// bihalofit block's default redshift axis starts at 0.
// ---------------------------------------------------------------------------
static py::array_t<double> lensing_counterterm_cut_rows(
    const py::object& plan,
    const py::object& weights_real,
    const py::object& weights_imag,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& ell,
    const int lmax,
    const py::object& model,
    const py::dict& ia,
    const py::array_t<int, py::array::c_style|py::array::forcecast>& bins,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& filters,
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& calibration,
    const std::string& part
  )
{
  const std::string caller = "lensing_counterterm_cut_rows";
  if (lensing_counterterms.cutoff <= 0.0) {
    throw py::value_error(caller + ": call init_lensing_counterterms first.");
  }
  const int mode = ("ir" == part) ? 0 : ("uv" == part) ? 1 :
                   ("all" == part) ? 2 : -1;
  if (mode < 0) {
    throw py::value_error(caller + ": part = '" + part + "'; use 'ir' (all "
      "sides at or below the cutoff), 'uv' (a side above it) or 'all'.");
  }
  lct_check_ell(caller, ell, lmax);
  std::vector<int> triplets, row_triplet, row_filter;
  int nfilter = 0;
  lct_row_tables(caller, bins, filters, triplets, row_triplet, row_filter,
                 nfilter);
  const int nrow = (int) bins.shape(0);
  const int ntriplet = (int) triplets.size()/3;
  const int nell = (int) ell.shape(0);

  const physics_model_3pcf* physical =
    cosmolike_interface::borrow_physics_model_3pcf(model);
  const physics_ia_3pcf parameters = cosmolike_interface::parameters_physics(ia);
  if (0.0 != parameters.feedback_amplitude || 0.0 != parameters.fb) {
    throw py::value_error(caller + ": the record applies baryonic feedback "
      "(feedback_amplitude or fb is nonzero); the cut integral reads the "
      "gravity-only bispectrum. Set both to 0.");
  }
  int nwindow = 0;
  physics_window_samples_3pcf(physical, &nwindow);
  if (0 != nwindow) {
    throw py::value_error(caller + ": the model holds a pixel window, which "
      "the cut integral does not apply; build the model without a window.");
  }

  // ---------------------------------------------------------------------
  // Line-of-sight tables of the model: redshift, distance and, per bin,
  // the combined kernel W_a = kappa_a chi (1 + z).
  // ---------------------------------------------------------------------
  int nbin = 0, nlos = 0;
  const double *los_z = NULL, *los_chi = NULL, *los_dchi = NULL;
  const double *los_lens = NULL, *los_shape = NULL;
  physics_radial_3pcf(physical, &nbin, &nlos, &los_z, &los_chi, &los_dchi,
                      &los_lens, &los_shape);
  if (nbin > LCT_MAX_BINS || nlos < 2) {
    throw py::value_error(caller + ": the model holds " +
      std::to_string(nbin) + " source bins and " + std::to_string(nlos) +
      " line-of-sight nodes; at most " + std::to_string(LCT_MAX_BINS) +
      " bins and at least 2 nodes are supported.");
  }
  if (calibration.ndim() != 1 || calibration.shape(0) < nbin) {
    throw py::value_error(caller + ": calibration must hold one shear "
      "calibration per source bin (" + std::to_string(nbin) + " bins).");
  }
  for (int t=0; t<3*ntriplet; t++) {
    if (triplets[t] >= nbin) {
      throw py::value_error(caller + ": a row names source bin " +
        std::to_string(triplets[t]) + "; the model holds " +
        std::to_string(nbin) + " bins.");
    }
  }
  const double amplitude = 1.5*physics_omega_m_3pcf(physical)
                           *std::pow(100.0/LCT_LIGHT_SPEED, 2);
  const double chi_max = los_chi[nlos - 1];
  const double table_step = chi_max/(LCT_KERNEL_NODES - 1);
  std::vector<double> table_z(LCT_KERNEL_NODES);
  std::vector<double> table_kappa((size_t) nbin*LCT_KERNEL_NODES);
  {
    std::vector<double> kernel((size_t) nbin*nlos);
    for (int b=0; b<nbin; b++) {
      physics_nla_kernel_3pcf(physical, &parameters, b,
                              kernel.data() + (size_t) b*nlos);
      for (int p=0; p<nlos; p++) {
        kernel[(size_t) b*nlos + p] /= los_chi[p]*(1.0 + los_z[p]);
      }
    }
    int segment = 0;
    for (int f=0; f<LCT_KERNEL_NODES; f++) {
      const double chi = std::min(f*table_step, chi_max);
      if (chi < los_chi[0]) {
        // between the observer (z = 0, kappa = A) and the first node
        const double fraction = chi/los_chi[0];
        table_z[f] = fraction*los_z[0];
        for (int b=0; b<nbin; b++) {
          table_kappa[(size_t) b*LCT_KERNEL_NODES + f] = amplitude
            + fraction*(kernel[(size_t) b*nlos] - amplitude);
        }
        continue;
      }
      while (segment < nlos - 2 && chi > los_chi[segment + 1]) {
        segment++;
      }
      const double fraction = (chi - los_chi[segment])
                              /(los_chi[segment + 1] - los_chi[segment]);
      table_z[f] = los_z[segment]
                   + fraction*(los_z[segment + 1] - los_z[segment]);
      for (int b=0; b<nbin; b++) {
        const double* row = kernel.data() + (size_t) b*nlos;
        table_kappa[(size_t) b*LCT_KERNEL_NODES + f] = row[segment]
          + fraction*(row[segment + 1] - row[segment]);
      }
    }
  }

  // ---------------------------------------------------------------------
  // Multipoles that can hold signal: the IR part vanishes for a triangle
  // whose longest side exceeds Lambda chi_max.
  // ---------------------------------------------------------------------
  const double cutoff = lensing_counterterms.cutoff;
  const double dlnchi = lensing_counterterms.dlnchi;
  const double x_max = std::log(chi_max);
  int nactive = nell;
  if (0 == mode) {
    nactive = 0;
    while (nactive < nell && ell.data()[nactive] < cutoff*chi_max) {
      nactive++;
    }
    // one node at or beyond the edge, where the IR part is zero, closes
    // the interpolation range
    nactive = std::min(nactive + 1, nell);
  }

  const double z_last = los_z[nlos - 1];
  const int* triplet_bins = triplets.data();
  const double* kappa_table = table_kappa.data();
  const double* z_table = table_z.data();
  const auto integrand = [=](
      const double l1,
      const double l2,
      const double l3,
      double* value
    ) -> bool
  {
    const double longest = std::max(l1, std::max(l2, l3));
    const double x_cut = std::log(longest/cutoff);
    double lower = std::log(longest/LCT_KMAX);
    double upper = x_max;
    if (0 == mode) {
      lower = x_cut;
    }
    if (1 == mode) {
      upper = std::min(x_cut, x_max);
    }
    if (!(upper > lower)) {
      return false;
    }
    const int count = std::max(1, (int) std::ceil((upper - lower)/dlnchi));
    const double half = 0.5*(upper - lower)/count;
    for (int t=0; t<ntriplet; t++) {
      value[t] = 0.0;
    }
    double kappa[LCT_MAX_BINS];
    for (int node=0; node<count*LCT_LOS_NODES; node++) {
      const int panel = node/LCT_LOS_NODES;
      const int q = node % LCT_LOS_NODES;
      const double chi = std::exp(lower
                                  + half*(2.0*panel + 1.0 + LCT_LOS_X[q]));
      const double weight = half*LCT_LOS_W[q];
      const double position = chi/table_step;
      const int index = std::min((int) position, LCT_KERNEL_NODES - 2);
      const double fraction = position - index;
      const double z = std::min(z_last, z_table[index]
        + fraction*(z_table[index + 1] - z_table[index]));
      const double matter = physics_matter_3pcf(physical, l1/chi, l2/chi,
                                                l3/chi, z, 0, 0.0);
      const double common = weight*(1.0 + z)*(1.0 + z)*(1.0 + z)*matter;
      for (int b=0; b<nbin; b++) {
        const double* row = kappa_table + (size_t) b*LCT_KERNEL_NODES;
        kappa[b] = row[index] + fraction*(row[index + 1] - row[index]);
      }
      for (int t=0; t<ntriplet; t++) {
        value[t] += common*kappa[triplet_bins[3*t]]
                    *kappa[triplet_bins[3*t + 1]]
                    *kappa[triplet_bins[3*t + 2]];
      }
    }
    return true;
  };

  py::array_t<double> result(nrow);
  std::fill_n(result.mutable_data(), nrow, 0.0);
  if (nactive < 4) {
    throw py::value_error(caller + ": fewer than 3 multipoles of the plan "
      "lie below cutoff*chi_max = " + std::to_string(cutoff*chi_max) +
      "; lower the plan's ell_min or raise the cutoff.");
  }
  const std::vector<double> coarse = lct_coarse_grid(ell.data()[0],
    ell.data()[nactive - 1], lensing_counterterms.dlnell);
  const std::vector<double> store = lct_multipoles(coarse.data(),
    (int) coarse.size(), lmax, ntriplet, lensing_counterterms.nmu,
    (2 == mode) ? 0.0 : cutoff*chi_max, integrand);
  const std::vector<double> map3 = lct_aperture(plan, weights_real,
    weights_imag, ell.data(), nell, nactive, coarse, lmax, ntriplet, nfilter,
    store);
  for (int row=0; row<nrow; row++) {
    double factor = 1.0;
    for (int leg=0; leg<3; leg++) {
      factor *= 1.0 + calibration.data()[bins.data()[3*row + leg]];
    }
    result.mutable_data()[row] = factor
      *map3[(size_t) row_triplet[row]*nfilter + row_filter[row]];
  }
  return result;
}

// ---------------------------------------------------------------------------
// One uniform axis of the bispectrum table: first node, step and count.
// lct_cell returns the lower node and the fraction of a linear read, with
// the coordinate held at the table boundary outside the axis.
// ---------------------------------------------------------------------------
struct lct_axis {
  double first = 0.0;
  double step = 1.0;
  int count = 0;
};

static inline void lct_cell(
    const lct_axis& axis,
    const double coordinate,
    int& index,
    double& fraction
  )
{
  double position = (coordinate - axis.first)/axis.step;
  position = std::max(0.0, std::min(position, axis.count - 1.0));
  index = std::min((int) position, axis.count - 2);
  fraction = position - index;
}

// ---------------------------------------------------------------------------
// Read one axis of the low-redshift bispectrum table and check it is
// uniform (the bihalofit producer writes uniform axes).
//
// Refuses: a missing key; fewer than 2 nodes; nodes that are not finite,
// increasing and equally spaced to 1e-8 of the step.
// ---------------------------------------------------------------------------
static lct_axis lct_read_axis(
    const py::dict& table,
    const char* key,
    std::vector<double>& nodes
  )
{
  if (!table.contains(key)) {
    throw py::value_error(std::string("lensing_counterterm_templates: the "
      "table has no '") + key + "' axis; pass the 'native' dictionary of "
      "the matter_bispectrum product.");
  }
  const auto values = py::array_t<double,
    py::array::c_style|py::array::forcecast>::ensure(table[key]);
  if (!values || values.ndim() != 1 || values.shape(0) < 2) {
    throw py::value_error(std::string("lensing_counterterm_templates: "
      "axis '") + key + "' must be one-dimensional with at least 2 nodes.");
  }
  nodes.assign(values.data(), values.data() + values.shape(0));
  lct_axis axis;
  axis.first = nodes[0];
  axis.count = (int) nodes.size();
  axis.step = (nodes[axis.count - 1] - nodes[0])/(axis.count - 1);
  for (int i=0; i<axis.count; i++) {
    const double uniform = axis.first + i*axis.step;
    if (!std::isfinite(nodes[i]) || !(axis.step > 0.0) ||
        std::abs(nodes[i] - uniform) > 1.0e-8*axis.step) {
      throw py::value_error(std::string("lensing_counterterm_templates: "
        "axis '") + key + "' must be finite, increasing and uniform.");
    }
  }
  return axis;
}

// ---------------------------------------------------------------------------
// The six counterterm templates as Map3, through the measurement's
// transform: T_k = route[t_k], with t_k written at the top of this block
// and Lambda, chi* from init_lensing_counterterms.
//
// The Taylor coefficients b_0, b_1, b_2 of (1 + z)^3 B in chi come from a
// dedicated low-redshift table of the gravity-only B (the 'native'
// dictionary of the matter_bispectrum product of a bihalofit block whose
// redshift axis starts at 0 and stops at a low redshift, with one fit node
// per table redshift: a derivative read between fit nodes is wrong). At
// every (k, u, v) node of the table, b_0 = B(z = 0) and
//
//   (1 + z)^3 B(z)/B(0) = sum_{n <= LCT_FIT_DEGREE} c_n (chi/chi_last)^n
//
// is fitted by least squares over the table redshifts; b_1 = b_0 c_1/chi_last
// and b_2 = b_0 c_2/chi_last^2. The table coordinates are those of the
// core: sides sorted a <= b <= c, k = b, u = a/b, v = (c - b)/a. ln b_0 and
// the ratios b_1/b_0, b_2/b_0 are read by linear interpolation in
// (ln k, ln u, v), held at the boundary outside the table.
//
// The line-of-sight rule is Gauss-Legendre in ln chi on equal panels from
// chi = l_c/LCT_KMAX to min(l_c/Lambda, chi*).
//
// Parameters:
//   plan, weights_real, weights_imag, ell, lmax - as in
//                  lensing_counterterm_cut_rows
//   nfilter      - unique radius triplets of the plan (weights_real.shape[0])
//   table        - low-redshift bispectrum table: z [nz], logk [nk],
//                  logu [nu], v [nv], log_bispectrum [nz*nk*nu*nv]
//   chi          - comoving distance [Mpc/h] at the table redshifts [nz]
//
// Returns:
//   T [6, nfilter] in the template order of LCT_TEMPLATE_P, LCT_TEMPLATE_O;
//   template k has the unit (Mpc/h)^(6 + p_k)
//
// Refuses: a call before init_lensing_counterterms; a table whose first
// redshift is not 0, with fewer than LCT_FIT_DEGREE + 2 redshifts, with
// nonuniform axes or a wrong array size; distances that do not start at 0
// and increase.
// ---------------------------------------------------------------------------
static py::array_t<double> lensing_counterterm_templates(
    const py::object& plan,
    const py::object& weights_real,
    const py::object& weights_imag,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& ell,
    const int lmax,
    const int nfilter,
    const py::dict& table,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& chi
  )
{
  const std::string caller = "lensing_counterterm_templates";
  if (lensing_counterterms.cutoff <= 0.0) {
    throw py::value_error(caller + ": call init_lensing_counterterms first.");
  }
  lct_check_ell(caller, ell, lmax);
  if (nfilter < 1) {
    throw py::value_error(caller + ": nfilter must be the number of unique "
      "radius triplets of the plan (weights_real.shape[0]).");
  }
  std::vector<double> z_nodes, k_nodes, u_nodes, v_nodes;
  const lct_axis z_axis = lct_read_axis(table, "z", z_nodes);
  const lct_axis k_axis = lct_read_axis(table, "logk", k_nodes);
  const lct_axis u_axis = lct_read_axis(table, "logu", u_nodes);
  const lct_axis v_axis = lct_read_axis(table, "v", v_nodes);
  const int nz = z_axis.count;
  const int nk = k_axis.count;
  const int nu = u_axis.count;
  const int nv = v_axis.count;
  if (0.0 != z_nodes[0] || nz < LCT_FIT_DEGREE + 2) {
    throw py::value_error(caller + ": the table starts at z = " +
      std::to_string(z_nodes[0]) + " with " + std::to_string(nz) +
      " redshifts; the Taylor fit needs a table that starts at z = 0 with "
      "at least " + std::to_string(LCT_FIT_DEGREE + 2) + " redshifts.");
  }
  if (!table.contains("log_bispectrum")) {
    throw py::value_error(caller + ": the table has no 'log_bispectrum'.");
  }
  const auto log_b = py::array_t<double,
    py::array::c_style|py::array::forcecast>::ensure(table["log_bispectrum"]);
  const size_t ncell = (size_t) nk*nu*nv;
  if (!log_b || (size_t) log_b.size() != (size_t) nz*ncell) {
    throw py::value_error(caller + ": log_bispectrum must hold nz*nk*nu*nv "
      "values in the order [z, logk, logu, v].");
  }
  if (chi.ndim() != 1 || chi.shape(0) != nz || 0.0 != chi.data()[0]) {
    throw py::value_error(caller + ": chi must hold the comoving distance "
      "[Mpc/h] at each of the " + std::to_string(nz) + " table redshifts, "
      "starting at chi(z = 0) = 0.");
  }
  for (int i=1; i<nz; i++) {
    if (!std::isfinite(chi.data()[i]) || chi.data()[i] <= chi.data()[i - 1]) {
      throw py::value_error(caller + ": chi must be finite and increasing.");
    }
  }

  // ---------------------------------------------------------------------
  // Least-squares rows: with V[z][n] = (chi_z/chi_last)^n, the coefficient
  // c_n of the fit is sum_z pinv[n][z] y_z, where pinv is the pseudo-inverse
  // of V from its singular value decomposition V = U S W^T.
  // ---------------------------------------------------------------------
  const int nfit = LCT_FIT_DEGREE + 1;
  const double chi_last = chi.data()[nz - 1];
  std::vector<double> pinv1(nz, 0.0), pinv2(nz, 0.0);
  {
    gsl_matrix* U = gsl_matrix_alloc(nz, nfit);
    gsl_matrix* W = gsl_matrix_alloc(nfit, nfit);
    gsl_vector* S = gsl_vector_alloc(nfit);
    gsl_vector* work = gsl_vector_alloc(nfit);
    for (int i=0; i<nz; i++) {
      double power = 1.0;
      for (int n=0; n<nfit; n++) {
        gsl_matrix_set(U, i, n, power);
        power *= chi.data()[i]/chi_last;
      }
    }
    gsl_linalg_SV_decomp(U, W, S, work);
    for (int i=0; i<nz; i++) {
      for (int j=0; j<nfit; j++) {
        const double term = gsl_matrix_get(U, i, j)/gsl_vector_get(S, j);
        pinv1[i] += gsl_matrix_get(W, 1, j)*term;
        pinv2[i] += gsl_matrix_get(W, 2, j)*term;
      }
    }
    gsl_matrix_free(U);
    gsl_matrix_free(W);
    gsl_vector_free(S);
    gsl_vector_free(work);
  }

  // ---------------------------------------------------------------------
  // Shape tables on [u][v][k] (k innermost, the line-of-sight direction):
  // ln b_0, b_1/b_0 and b_2/b_0.
  // ---------------------------------------------------------------------
  std::vector<double> shape0(ncell), shape1(ncell), shape2(ncell);
  {
    std::vector<double> cube(nz);
    for (int i=0; i<nz; i++) {
      cube[i] = std::pow(1.0 + z_nodes[i], 3);
    }
    const double* source = log_b.data();
    #pragma omp parallel for schedule(static)
    for (int ik=0; ik<nk; ik++) {
      for (int iu=0; iu<nu; iu++) {
        for (int iv=0; iv<nv; iv++) {
          const size_t cell = ((size_t) ik*nu + iu)*nv + iv;
          const double reference = source[cell];
          double first = 0.0, second = 0.0;
          for (int i=0; i<nz; i++) {
            const double ratio = cube[i]
              *std::exp(source[(size_t) i*ncell + cell] - reference);
            first += pinv1[i]*ratio;
            second += pinv2[i]*ratio;
          }
          const size_t target = ((size_t) iu*nv + iv)*nk + ik;
          shape0[target] = reference;
          shape1[target] = first/chi_last;
          shape2[target] = second/(chi_last*chi_last);
        }
      }
    }
  }

  const double cutoff = lensing_counterterms.cutoff;
  const double dlnchi = lensing_counterterms.dlnchi;
  const double x_star = std::log(lensing_counterterms.chi_star);
  const double* table0 = shape0.data();
  const double* table1 = shape1.data();
  const double* table2 = shape2.data();
  const auto integrand = [=](
      const double l1,
      const double l2,
      const double l3,
      double* value
    ) -> bool
  {
    // sorted sides a <= b <= c and the fixed shape cell of the triangle
    const double a = std::min(l1, std::min(l2, l3));
    const double c = std::max(l1, std::max(l2, l3));
    const double b = std::max(std::min(l1, l2), std::min(std::max(l1, l2), l3));
    const double lower = std::log(c/LCT_KMAX);
    const double upper = std::min(std::log(c/cutoff), x_star);
    if (!(upper > lower)) {
      return false;
    }
    int iu, iv;
    double fu, fv;
    lct_cell(u_axis, std::log(a/b), iu, fu);
    lct_cell(v_axis, std::min(1.0, (c - b)/a), iv, fv);
    const double corner[4] = {(1.0 - fu)*(1.0 - fv), (1.0 - fu)*fv,
                              fu*(1.0 - fv), fu*fv};
    const size_t offset[4] = {
      ((size_t) iu*nv + iv)*nk,
      ((size_t) iu*nv + iv + 1)*nk,
      ((size_t) (iu + 1)*nv + iv)*nk,
      ((size_t) (iu + 1)*nv + iv + 1)*nk
    };
    const int count = std::max(1, (int) std::ceil((upper - lower)/dlnchi));
    const double half = 0.5*(upper - lower)/count;
    const double lnb = std::log(b);
    for (int k=0; k<LCT_NTEMPLATE; k++) {
      value[k] = 0.0;
    }
    for (int node=0; node<count*LCT_LOS_NODES; node++) {
      const int panel = node/LCT_LOS_NODES;
      const int q = node % LCT_LOS_NODES;
      const double x = lower + half*(2.0*panel + 1.0 + LCT_LOS_X[q]);
      const double chi_node = std::exp(x);
      const double weight = half*LCT_LOS_W[q];
      int ik;
      double fk;
      lct_cell(k_axis, lnb - x, ik, fk);
      double log0 = 0.0, ratio1 = 0.0, ratio2 = 0.0;
      for (int n=0; n<4; n++) {
        const size_t cell = offset[n] + ik;
        log0 += corner[n]*(table0[cell] + fk*(table0[cell + 1] - table0[cell]));
        ratio1 += corner[n]*(table1[cell]
                             + fk*(table1[cell + 1] - table1[cell]));
        ratio2 += corner[n]*(table2[cell]
                             + fk*(table2[cell + 1] - table2[cell]));
      }
      const double b0 = weight*std::exp(log0);
      value[0] += b0;
      value[1] += chi_node*b0;
      value[2] += chi_node*ratio1*b0;
      value[3] += chi_node*chi_node*b0;
      value[4] += chi_node*chi_node*ratio1*b0;
      value[5] += chi_node*chi_node*ratio2*b0;
    }
    return true;
  };

  const int nell = (int) ell.shape(0);
  const std::vector<double> coarse = lct_coarse_grid(ell.data()[0],
    ell.data()[nell - 1], lensing_counterterms.dlnell);
  const std::vector<double> store = lct_multipoles(coarse.data(),
    (int) coarse.size(), lmax, LCT_NTEMPLATE, lensing_counterterms.nmu,
    cutoff*lensing_counterterms.chi_star, integrand);
  const std::vector<double> map3 = lct_aperture(plan, weights_real,
    weights_imag, ell.data(), nell, nell, coarse, lmax, LCT_NTEMPLATE,
    nfilter, store);
  py::array_t<double> result({LCT_NTEMPLATE, nfilter});
  std::copy(map3.begin(), map3.end(), result.mutable_data());
  return result;
}

// ---------------------------------------------------------------------------
// The mean inverse source distance m_a = <1/chi>_a of every source bin,
//
//   m_a = int dz n_a(z)/chi(z) / int dz n_a(z),
//
// by the trapezoid rule on the source redshift grid. chi(z) is a cubic
// spline of the supplied distances. A first source node at z = 0 is the
// observer (chi = 0, whatever rounding the distance table holds there) and
// must have n_a = 0; n_a and chi then both rise linearly from zero across
// the first cell, and n_a/chi at the observer takes its value at the
// second node.
//
// m_a diverges logarithmically for an n_a that does not vanish toward
// z = 0. A negative photo-z shift moves sources there: the likelihood
// pins n_a(0) = 0, and m_a of such a bin then depends on the source grid
// step (the validation study quotes the size).
//
// Refuses: malformed arrays; source redshifts that do not increase, start
// below 0 or leave the distance table; a distance that is not positive at
// a source redshift above 0; a bin with n_a != 0 at z = 0, or whose n(z)
// does not integrate to a positive number.
// ---------------------------------------------------------------------------
static std::vector<double> lct_inverse_distances(
    const std::string& caller,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& z,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& chi,
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& source_z,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& sources
  )
{
  if (z.ndim() != 1 || chi.ndim() != 1 || z.shape(0) != chi.shape(0) ||
      z.shape(0) < 4) {
    throw py::value_error(caller + ": z and chi must be one-dimensional "
      "arrays of the same length (at least 4 nodes).");
  }
  if (source_z.ndim() != 1 || sources.ndim() != 2 || source_z.shape(0) < 2 ||
      sources.shape(1) != source_z.shape(0) || sources.shape(0) == 0) {
    throw py::value_error(caller + ": sources must be [bin, nz] on the "
      "source_z grid [nz].");
  }
  const int nz = (int) z.shape(0);
  const int nsource = (int) source_z.shape(0);
  const int nbin = (int) sources.shape(0);
  for (int i=1; i<nz; i++) {
    if (!(z.data()[i] > z.data()[i - 1]) ||
        !(chi.data()[i] > chi.data()[i - 1])) {
      throw py::value_error(caller + ": z and chi must be increasing.");
    }
  }
  for (int i=1; i<nsource; i++) {
    if (!(source_z.data()[i] > source_z.data()[i - 1])) {
      throw py::value_error(caller + ": source_z must be increasing.");
    }
  }
  if (source_z.data()[0] < 0.0 || source_z.data()[0] < z.data()[0] ||
      source_z.data()[nsource - 1] > z.data()[nz - 1]) {
    throw py::value_error(caller + ": the source redshifts must start at "
      "or above 0 and stay inside the distance table.");
  }
  const bool observer = (0.0 == source_z.data()[0]);
  gsl_interp_accel* accel = gsl_interp_accel_alloc();
  gsl_spline* spline = gsl_spline_alloc(gsl_interp_cspline, nz);
  gsl_spline_init(spline, z.data(), chi.data(), nz);
  std::vector<double> distance(nsource);
  for (int i=0; i<nsource; i++) {
    distance[i] = gsl_spline_eval(spline, source_z.data()[i], accel);
  }
  gsl_spline_free(spline);
  gsl_interp_accel_free(accel);
  for (int i=(observer ? 1 : 0); i<nsource; i++) {
    if (!(distance[i] > 0.0)) {
      throw py::value_error(caller + ": the distance table gives a "
        "distance that is not positive at source redshift " +
        std::to_string(source_z.data()[i]) + ".");
    }
  }

  std::vector<double> inverse(nbin, 0.0);
  for (int b=0; b<nbin; b++) {
    const double* density = sources.data() + (size_t) b*nsource;
    if (observer && 0.0 != density[0]) {
      throw py::value_error(caller + ": source bin " + std::to_string(b) +
        " has a nonzero n(z) at the observer (z = 0), where the mean "
        "inverse distance diverges. Set n(z) to 0 at z = 0.");
    }
    double norm = 0.0, sum = 0.0;
    for (int i=1; i<nsource; i++) {
      const double dz = source_z.data()[i] - source_z.data()[i - 1];
      norm += 0.5*dz*(density[i] + density[i - 1]);
      const double upper = density[i]/distance[i];
      const double lower = (observer && 1 == i)
                           ? upper : density[i - 1]/distance[i - 1];
      sum += 0.5*dz*(upper + lower);
    }
    if (!(norm > 0.0) || !std::isfinite(sum)) {
      throw py::value_error(caller + ": source bin " + std::to_string(b) +
        " has an n(z) that does not integrate to a positive number.");
    }
    inverse[b] = sum/norm;
  }
  return inverse;
}

// ---------------------------------------------------------------------------
// The two constants of the low-distance lensing efficiency
// kappa_a = A (1 - m_a chi).
//
// Parameters:
//   z, chi   - redshifts and comoving distances [Mpc/h] of the background
//   source_z - source redshift grid [nz]
//   sources  - n(z) of every bin [bin, nz] (any normalization)
//   omega_m  - matter density fraction today
//
// Returns:
//   dictionary with A [(h/Mpc)^2] = (3/2) omega_m (100/c)^2 and
//   m [h/Mpc] = <1/chi>_a per bin
// ---------------------------------------------------------------------------
static py::dict lensing_counterterm_kernel_constants(
    const py::array_t<double, py::array::c_style|py::array::forcecast>& z,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& chi,
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& source_z,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& sources,
    const double omega_m
  )
{
  const std::string caller = "lensing_counterterm_kernel_constants";
  if (!std::isfinite(omega_m) || omega_m <= 0.0) {
    throw py::value_error(caller + ": omega_m must be finite and positive.");
  }
  const std::vector<double> inverse = lct_inverse_distances(caller, z, chi,
    source_z, sources);
  py::array_t<double> m(inverse.size());
  std::copy(inverse.begin(), inverse.end(), m.mutable_data());
  py::dict result;
  result["A"] = 1.5*omega_m*std::pow(100.0/LCT_LIGHT_SPEED, 2);
  result["m"] = m;
  return result;
}

// ---------------------------------------------------------------------------
// The counterterm templates per data row at unit amplitude:
//
//   rows[k][row] = A^3 (-1)^n_k e_n_k(m_a, m_b, m_c) T_k[radius of the row]
//                  (1 + m^cal_a)(1 + m^cal_b)(1 + m^cal_c),
//
// with (a, b, c) the source triplet of the row, n_k = p_k - o_k and e_n the
// elementary symmetric polynomials of the mean inverse distances. A and m_a
// follow the cosmology and the shifted n(z) of the current point; the
// templates T_k are fixed inputs. The likelihood adds sum_k c_k rows[k] to
// the IR rows.
//
// Parameters:
//   templates   - T [6, nfilter] of lensing_counterterm_templates
//   bins        - source triplet of every row [row, 3], the plan's rows
//   filters     - aperture radii of every row [row, 3] in radians
//   z, chi, source_z, sources, omega_m - as in
//                 lensing_counterterm_kernel_constants
//   calibration - multiplicative shear calibration per source bin
//
// Returns:
//   rows [6, row]
//
// Refuses: templates not shaped [6, unique radius triplets of the rows];
// a source bin outside sources or calibration; malformed arrays.
// ---------------------------------------------------------------------------
static py::array_t<double> lensing_counterterm_template_rows(
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& templates,
    const py::array_t<int, py::array::c_style|py::array::forcecast>& bins,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& filters,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& z,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& chi,
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& source_z,
    const py::array_t<double, py::array::c_style|py::array::forcecast>& sources,
    const double omega_m,
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& calibration
  )
{
  const std::string caller = "lensing_counterterm_template_rows";
  std::vector<int> triplets, row_triplet, row_filter;
  int nfilter = 0;
  lct_row_tables(caller, bins, filters, triplets, row_triplet, row_filter,
                 nfilter);
  if (templates.ndim() != 2 || templates.shape(0) != LCT_NTEMPLATE ||
      templates.shape(1) != nfilter) {
    throw py::value_error(caller + ": templates must be [6, " +
      std::to_string(nfilter) + "], one column per unique radius triplet of "
      "the rows.");
  }
  if (!std::isfinite(omega_m) || omega_m <= 0.0) {
    throw py::value_error(caller + ": omega_m must be finite and positive.");
  }
  const std::vector<double> inverse = lct_inverse_distances(caller, z, chi,
    source_z, sources);
  const int nbin = (int) inverse.size();
  const int nrow = (int) bins.shape(0);
  if (calibration.ndim() != 1 || calibration.shape(0) < nbin) {
    throw py::value_error(caller + ": calibration must hold one shear "
      "calibration per source bin (" + std::to_string(nbin) + " bins).");
  }
  const double amplitude = 1.5*omega_m*std::pow(100.0/LCT_LIGHT_SPEED, 2);
  const double cube = amplitude*amplitude*amplitude;
  py::array_t<double> result({LCT_NTEMPLATE, nrow});
  for (int row=0; row<nrow; row++) {
    double m[3];
    double factor = cube;
    for (int leg=0; leg<3; leg++) {
      const int bin = bins.data()[3*row + leg];
      if (bin >= nbin) {
        throw py::value_error(caller + ": row " + std::to_string(row) +
          " names source bin " + std::to_string(bin) + "; sources holds " +
          std::to_string(nbin) + " bins.");
      }
      m[leg] = inverse[bin];
      factor *= 1.0 + calibration.data()[bin];
    }
    const double symmetric[3] = {
      1.0,
      m[0] + m[1] + m[2],
      m[0]*m[1] + m[0]*m[2] + m[1]*m[2]
    };
    for (int k=0; k<LCT_NTEMPLATE; k++) {
      const int n = LCT_TEMPLATE_P[k] - LCT_TEMPLATE_O[k];
      const double sign = (0 == n % 2) ? 1.0 : -1.0;
      result.mutable_data()[(size_t) k*nrow + row] = factor*sign*symmetric[n]
        *templates.data()[(size_t) k*nfilter + row_filter[row]];
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Covariance with the counterterm amplitudes marginalized analytically.
//
// An amplitude c_k with a Gaussian prior of width sigma around 1 that
// multiplies a fixed row vector t_k is integrated out of a Gaussian
// likelihood by the replacement
//
//   C -> C + sigma^2 sum_k t_k t_k^T
//
// on the rows that hold t_k, with the model evaluated at c_k = 1.
//
// Parameters:
//   covariance  - covariance of the full data vector [n, n]
//   rows        - index in the data vector of every Map3 row [nmap]
//   templates   - template rows t_k at unit amplitude [ntemplate, nmap]
//   prior_width - sigma (0 returns a copy of the covariance)
//
// Returns:
//   the new covariance [n, n]
//
// Refuses: a width that is negative or not finite; a covariance that is
// not square; a row index outside it or repeated; templates not shaped
// [ntemplate, nmap] or not finite.
// ---------------------------------------------------------------------------
static py::array_t<double> lensing_counterterm_covariance(
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& covariance,
    const py::array_t<long long,
      py::array::c_style|py::array::forcecast>& rows,
    const py::array_t<double,
      py::array::c_style|py::array::forcecast>& templates,
    const double prior_width
  )
{
  const std::string caller = "lensing_counterterm_covariance";
  if (!std::isfinite(prior_width) || prior_width < 0.0) {
    throw py::value_error(caller + ": prior_width = " +
      std::to_string(prior_width) + "; a finite width >= 0 is required "
      "(0 = no analytic marginalization).");
  }
  if (covariance.ndim() != 2 || covariance.shape(0) != covariance.shape(1)) {
    throw py::value_error(caller + ": covariance must be a square matrix.");
  }
  const py::ssize_t size = covariance.shape(0);
  if (rows.ndim() != 1 || templates.ndim() != 2 ||
      templates.shape(1) != rows.shape(0)) {
    throw py::value_error(caller + ": templates must be [template, row] "
      "with one column per entry of rows.");
  }
  const py::ssize_t nmap = rows.shape(0);
  std::vector<char> seen(size, 0);
  for (py::ssize_t i=0; i<nmap; i++) {
    const long long row = rows.data()[i];
    if (row < 0 || row >= size || seen[row]) {
      throw py::value_error(caller + ": rows must be distinct indices of "
        "the data vector (entry " + std::to_string(i) + " is " +
        std::to_string(row) + ").");
    }
    seen[row] = 1;
  }
  for (py::ssize_t i=0; i<templates.size(); i++) {
    if (!std::isfinite(templates.data()[i])) {
      throw py::value_error(caller + ": every template value must be finite.");
    }
  }
  py::array_t<double> result({size, size});
  std::copy(covariance.data(), covariance.data() + size*size,
            result.mutable_data());
  const double variance = prior_width*prior_width;
  for (py::ssize_t k=0; k<templates.shape(0); k++) {
    const double* t = templates.data() + k*nmap;
    for (py::ssize_t i=0; i<nmap; i++) {
      double* line = result.mutable_data() + rows.data()[i]*size;
      for (py::ssize_t j=0; j<nmap; j++) {
        line[rows.data()[j]] += variance*t[i]*t[j];
      }
    }
  }
  return result;
}

// Register the existing two-point initializers and spectra beside the
// three-point kernels. Both probes use this project's native state.
PYBIND11_MODULE(cosmolike_des_3pcf_interface, module)
{
  module.doc() =
      "Physical shear bispectra, transforms and aperture covariance.";
  cosmolike_interface::bind_threepcf(module);
  cosmolike_interface::bind_threepcf_physics(module);
  cosmolike_interface::bind_threepcf_transform(module);
  // has_covariance tells Python which build it loaded: True when the
  // covariance functions exist, False when the build omitted them, so
  // Python code can check the build before calling a covariance function.
#ifndef COSMOLIKE_NO_COVARIANCE
  cosmolike_interface::bind_threepcf_covariance(module);
  module.attr("has_covariance") = true;
#else
  module.attr("has_covariance") = false;
#endif


  module.def("init_ntable_ell_internal",
      &cosmolike_interface::init_ntable_ell_internal,
      "Coarse exact-quadrature ell nodes of the C_ss/C_gs/C_gk/C_ks "
      "tables and of the scale-cut tables' ell axis, cubic-spline "
      "upsampled to N_ell; 0 = exact per-node quadrature",
      (py::arg("nell_internal") = 192).none(false)
    );

  // accuracy_boost multiplies the baseline table sizes; integration_accuracy
  // selects the fixed-order quadrature tables. Each integration_accuracy_<xy>
  // multiplies the quadrature order of one projected probe (ss = shear-shear,
  // gs = galaxy-shear, gg = galaxy-galaxy, k = CMB lensing; the c and n
  // factors belong to the cluster probes). The likelihood passes only
  // integration_accuracy_ss, from its yaml key, because this project
  // computes only shear rows; the other factors keep the shared signature
  // and stay at 1. The comment above init_accuracy_boost in the core's
  // generic_interface.cpp defines each table.
  module.def("init_accuracy_boost",
      &cosmolike_interface::init_accuracy_boost,
      "Init accuracy and sampling Boost (may slow down Cosmolike a lot)",
      (py::arg("accuracy_boost") = 1.0).none(false),
      (py::arg("integration_accuracy") = 0).none(false),
      (py::arg("integration_accuracy_ss") = 1.0).none(false),
      (py::arg("integration_accuracy_gs") = 1.0).none(false),
      (py::arg("integration_accuracy_gg") = 1.0).none(false),
      (py::arg("integration_accuracy_gk") = 1.0).none(false),
      (py::arg("integration_accuracy_ks") = 1.0).none(false),
      (py::arg("integration_accuracy_kk") = 1.0).none(false),
      (py::arg("integration_accuracy_cg") = 1.0).none(false),
      (py::arg("integration_accuracy_cc") = 1.0).none(false),
      (py::arg("integration_accuracy_cs") = 1.0).none(false),
      (py::arg("integration_accuracy_n") = 1.0).none(false)
    );

  module.def("init_photoz_histogram_akima",
      &cosmolike_interface::init_photoz_histogram_akima,
      "Select n(z): 0 original midpoint curve, 1 histogram + Akima",
      (py::arg("enabled") = 0).none(false),
      (py::arg("preparation_factor") = 3).none(false)
    );

  module.def("init_photoz_conventions",
      &cosmolike_interface::init_photoz_conventions,
      "Set the n(z) interpolation type (0: cspline, 1: linear, 2+: steffen) "
      "and the n(z) file z-column convention (0: Z_LOW, 1: Z_MID)",
      (py::arg("interpolation_type") = 0).none(false),
      (py::arg("zmid_convention") = 0).none(false)
    );

  module.def("init_fpt_internal_boost",
      &cosmolike_interface::init_fpt_internal_boost,
      "Set the C-FAST-PT internal (convolution) grid as a fraction of the "
      "output table (1.0 = grids equal, the exact legacy path)",
      (py::arg("internal_boost") = 1.0).none(false)
    );

  module.def("init_include_halo_IA",
      &cosmolike_interface::init_include_halo_IA,
      "Cosmic shear and ggl: 0 = the init_IA model (default), 1 = "
      "halo-model IA (Fortuna et al. 2021; NLA, Limber gs, no HOD)",
      (py::arg("include_halo_IA") = 0).none(false)
    );

  module.def("init_velocity_shear",
      &init_velocity_shear,
      "Set the quadrature sizes of the velocity-shear loop integrals of the "
      "two-point prediction: nk output wavenumbers, nq radial nodes "
      "(uniform in ln q) and nmu Gauss-Legendre angular nodes",
      py::arg("nk").none(false),
      py::arg("nq").none(false),
      py::arg("nmu").none(false)
    );

  module.def("velocity_shear_spectra",
      &velocity_shear_spectra,
      "The four velocity-shear loop spectra of the current cosmology at "
      "a = 1: dictionary with k [h/Mpc] and X, P_0EtE, P_E2tE, P_tEtE "
      "[(Mpc/h)^3]"
    );

  module.def("velocity_shear_power_rows",
      &velocity_shear_power_rows,
      "E-mode shear power added by the velocity-shear IA operator "
      "(C_t = ct C_1) for the requested source-bin pairs, [row, ell]; "
      "add it to the E-mode rows of shear_power_rows",
      py::arg("ell").none(false),
      py::arg("bins").none(false),
      py::arg("ct").none(false)
    );

  module.def("init_lensing_counterterms",
      &init_lensing_counterterms,
      "Set the lensing-counterterm settings of the Map3 rows: the wavenumber "
      "cutoff Lambda [h/Mpc], the largest lens distance chi_star [Mpc/h] of "
      "the templates, the largest ln chi panel of the line-of-sight rule, "
      "the largest ln ell step of the coarse multipole grid, the "
      "Gauss-Legendre node count of the Legendre integral in mu and the "
      "Legendre degree of the transform plan",
      py::arg("cutoff").none(false),
      py::arg("chi_star").none(false),
      py::arg("dlnchi").none(false),
      py::arg("dlnell").none(false),
      py::arg("nmu").none(false),
      py::arg("lmax").none(false)
    );

  module.def("lensing_counterterm_cut_rows",
      &lensing_counterterm_cut_rows,
      "Map3 rows of the matter bispectrum with the sharp wavenumber cut of "
      "init_lensing_counterterms, through the transform plan: part 'ir' "
      "(every side at or below the cutoff), 'uv' (a side above it) or "
      "'all'; [row]",
      py::arg("plan").none(false),
      py::arg("weights_real").none(false),
      py::arg("weights_imag").none(false),
      py::arg("ell").none(false),
      py::arg("lmax").none(false),
      py::arg("model").none(false),
      py::arg("ia").none(false),
      py::arg("bins").none(false),
      py::arg("filters").none(false),
      py::arg("calibration").none(false),
      py::arg("part").none(false)
    );

  module.def("lensing_counterterm_templates",
      &lensing_counterterm_templates,
      "The six lensing-counterterm templates as Map3 through the transform "
      "plan, from a low-redshift table of the gravity-only matter "
      "bispectrum; [6, nfilter], template k in (Mpc/h)^(6 + p_k)",
      py::arg("plan").none(false),
      py::arg("weights_real").none(false),
      py::arg("weights_imag").none(false),
      py::arg("ell").none(false),
      py::arg("lmax").none(false),
      py::arg("nfilter").none(false),
      py::arg("table").none(false),
      py::arg("chi").none(false)
    );

  module.def("lensing_counterterm_kernel_constants",
      &lensing_counterterm_kernel_constants,
      "Constants of the low-distance lensing efficiency A (1 - m_a chi): "
      "dictionary with A [(h/Mpc)^2] and m [h/Mpc] per source bin",
      py::arg("z").none(false),
      py::arg("chi").none(false),
      py::arg("source_z").none(false),
      py::arg("sources").none(false),
      py::arg("omega_m").none(false)
    );

  module.def("lensing_counterterm_template_rows",
      &lensing_counterterm_template_rows,
      "The lensing-counterterm templates per Map3 row at unit amplitude, "
      "A^3 (-1)^n e_n(m_a, m_b, m_c) T_k times the shear calibration; "
      "[6, row]",
      py::arg("templates").none(false),
      py::arg("bins").none(false),
      py::arg("filters").none(false),
      py::arg("z").none(false),
      py::arg("chi").none(false),
      py::arg("source_z").none(false),
      py::arg("sources").none(false),
      py::arg("omega_m").none(false),
      py::arg("calibration").none(false)
    );

  module.def("lensing_counterterm_covariance",
      &lensing_counterterm_covariance,
      "Covariance with the lensing-counterterm amplitudes marginalized: "
      "C + prior_width^2 sum_k t_k t_k^T on the Map3 rows",
      py::arg("covariance").none(false),
      py::arg("rows").none(false),
      py::arg("templates").none(false),
      py::arg("prior_width").none(false)
    );

  module.def("init_cosmo_runmode",
      &cosmolike_interface::init_cosmo_runmode,
      "Init Run Mode (should we force the matter power spectrum to be linear)",
      py::arg("is_linear").none(false)
    );

  module.def("init_IA",
      &cosmolike_interface::init_IA_fastpt,
      "Init IA related options",
      py::arg("ia_model").none(false).noconvert(),
      py::arg("ia_redshift_evolution").none(false).noconvert(),
      py::arg("ia_code").none(false).noconvert()
    );

  module.def("init_probes",
      &cosmolike_interface::init_probes,
      "Init Probes (cosmic shear or 2x2pt or 3x2pt...)",
      py::arg("possible_probes").none(false)
    );

  module.def("initial_setup",
      []() {
        cosmolike_interface::initial_setup();
        cosmolike_interface::reset_threepcf_joint_data();
      },
      "Initialize Cosmolike Variables to their Default Values"
    );

  module.def("init_lens_sample_size",
      &cosmolike_interface::set_lens_sample_size,
      "Set the lens number of tomo bins",
      py::arg("Ntomo").none(false).noconvert()
    );

  module.def("init_source_sample_size",
      &cosmolike_interface::set_source_sample_size,
      "Set the source number of tomo bins",
      py::arg("Ntomo").none(false).noconvert()
    );

  module.def("init_ntomo_powerspectra",
    &cosmolike_interface::init_ntomo_powerspectra,
    "Set the number of power spectra"
  );

  // Install the feedback-corrected nonlinear spectrum after the owned
  // 3pcf model has copied its DMO inputs. The shared setter performs the
  // same validation and cache invalidation as set_cosmology below.
  module.def("set_non_linear_power_spectrum",
      &cosmolike_interface::set_non_linear_power_spectrum,
      "Set ln P_nonlinear on the current log10(k), z grid in Fortran order",
      py::arg("log10k"),
      py::arg("z"),
      py::arg("lnP")
    );

  module.def("set_cosmology",
      [](const double omega_matter,
         const double hubble,
         arma::Col<double> io_log10k_2D,
         arma::Col<double> io_z_2D,
         arma::Col<double> io_lnP_linear,
         arma::Col<double> io_lnP_nonlinear,
         arma::Col<double> io_G,
         arma::Col<double> io_z_1D,
         arma::Col<double> io_chi,
         const double omega_baryon,
         std::vector<double> io_z_G,
         const double omega_nu_h2,
         std::vector<double> io_lnP_linear_cb)
      {
        spdlog::debug("\x1b[90m{}\x1b[0m: Begins", "set_cosmology");
        using namespace cosmolike_interface;
        set_cosmological_parameters(omega_matter, omega_baryon, hubble,
                                    omega_nu_h2);
        set_linear_power_spectrum(io_log10k_2D,io_z_2D,io_lnP_linear);
        // the linear P_cb (cold dark matter + baryons) on the grid of
        // lnP_linear, after it: sigma_cb^2(M,a) supplies
        // all halo statistics. An empty list removes the table of
        // the previous call, so a stale P_cb is never read.
        if (io_lnP_linear_cb.empty()) {
          clear_linear_power_spectrum_cb();
        }
        else {
          set_linear_power_spectrum_cb(io_log10k_2D, io_z_2D,
                                       arma::Col<double>(io_lnP_linear_cb));
        }
        set_non_linear_power_spectrum(io_log10k_2D,io_z_2D,io_lnP_nonlinear);
        // growfac reads G linearly in z: the likelihood samples G on its
        // dense 1D grid (z_G) instead of the coarse z_2D grid of the power
        // spectra (whose size CAMB's transfer redshifts cap), because the
        // halo model, the IA amplitudes and f_growth inherit the error of
        // that linear read. Without z_G, G is sampled on z_2D.
        if (io_z_G.empty()) {
          set_growth(io_z_2D, io_G);
        }
        else {
          set_growth(arma::Col<double>(io_z_G), io_G);
        }
        set_distances(io_z_1D,io_chi);
        spdlog::debug("\x1b[90m{}\x1b[0m: Ends", "set_cosmology");
      },
      "Set Cosmological Parameters, Distance, Matter Power Spectrum, Growth "
      "Factor, and the massive-neutrino density and linear P_cb of the halo "
      "model",
       py::arg("omegam").none(false),
       py::arg("H0").none(false),
       py::arg("log10k_2D").none(false),
       py::arg("z_2D").none(false),
       py::arg("lnP_linear").none(false),
       py::arg("lnP_nonlinear").none(false),
       py::arg("G").none(false),
       py::arg("z_1D").none(false),
       py::arg("chi").none(false),
       py::arg("omegab") = 0.0,
       py::arg("z_G") = std::vector<double>(),
       // Omega_nu h^2 of the massive neutrinos (CAMB's omnuh2)
       py::arg("omegan2") = 0.0,
       // ln P_cb [(Mpc/h)^3], flattened as lnP_linear; empty = none
       py::arg("lnP_linear_cb") = std::vector<double>(),
       py::return_value_policy::move
    );

  module.def("set_nuisance_ia",
      &cosmolike_interface::set_nuisance_IA,
      "Set nuisance Intrinsic Aligment (IA) amplitudes",
      py::arg("A1").none(false),
      py::arg("A2").none(false),
      py::arg("B_TA").none(false),
      py::return_value_policy::move
    );

  module.def("set_nuisance_shear_calib",
      &cosmolike_interface::set_nuisance_shear_calib,
      "Set nuisance shear calibration amplitudes",
      py::arg("M").none(false),
      py::return_value_policy::move
    );

  module.def("set_nuisance_shear_photoz",
      &cosmolike_interface::set_nuisance_shear_photoz,
      "Set nuisance shear photo-z bias amplitudes",
      py::arg("bias").none(false),
      py::return_value_policy::move
    );

  module.def("set_lens_sample",
      &cosmolike_interface::set_lens_sample,
      "Set the lens n(z) from a numpy n(z) histogram",
      py::arg("nofz").none(false)
    );

  module.def("set_source_sample",
      &cosmolike_interface::set_source_sample,
      "Set the source n(z) from a numpy n(z) histogram",
      py::arg("nofz").none(false)
    );

  module.def("reset_bary_struct",
      &reset_bary_struct,
       "Set the Baryon Functions to not contaminate the MPS w/ Baryon effects"
    );

  module.def("C_ss_tomo_limber",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::C_ss_tomo_limber_cpp
      ),
      "Compute shear-shear (fourier - limber) data vector at a single"
      " tomographic bin and ell value",
      py::arg("l").none(false).noconvert(),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert()
    );

  module.def("C_ss_tomo_limber",
      py::overload_cast<arma::Col<double>>(
        &cosmolike_interface::C_ss_tomo_limber_cpp),
      "Compute shear-shear (fourier - limber) data vector at all tomographic"
      " bins and many ell (vectorized)",
      py::arg("l").none(false),
      py::return_value_policy::move
    );
}
