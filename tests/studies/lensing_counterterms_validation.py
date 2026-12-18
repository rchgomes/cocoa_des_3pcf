"""Measure the accuracy of the lensing-counterterm templates of Map3.

With `lensing_counterterms: true` the likelihood models the part of each
Map3 row above a wavenumber cutoff Lambda (the "UV" part: triangles with a
side above Lambda) by six templates. This study pushes the full gravity-only
model, its UV part and the templates through one bispectrum -> 3PCF -> Map3
transform and records how well the templates at unit amplitude reproduce the
UV part, for several cutoffs and template distance limits chi*.

Four parts, one per run:

  scan     the project's DES Y3 source n(z) at the fiducial point of
           EXAMPLE_EVALUATE3.yaml, on a wide transform (30 side bins from
           0.5 to 400 arcmin) and eight aperture radii from 10 to 113
           arcmin.
  handout  the configuration of a separately written prototype of the method
           (its reference file, source n(z) and cosmology are read from a
           folder outside the repository, named with --handout): 25 side
           bins from 0.5 to 200 arcmin, Legendre degree 50 and 30 radii
           from 1 to 120 arcmin. The record holds the ratios of this
           project's values to the prototype's.
  switch   the likelihood of EXAMPLE_EVALUATE3.yaml with and without
           lensing_counterterms at the example's fiducial point: the Map3
           rows of both models, the chi2 between them, the evaluation
           times, and a test with a deliberately wrong small-scale signal
           (data = IR + s UV for s = 0.5, 0.8, 1.2): the chi2 of the
           standard model against it, and the chi2 left once the six
           amplitudes are fitted or marginalized.
  grid     the mean inverse source distances m_a at the same point with
           the photo-z shifts at 0 and at -0.018, for the source n(z)
           grid of the likelihood (source_nz) and for twice its nodes.

Run from activated Cocoa (each part takes several minutes on four threads):

    python projects/des_3pcf/tests/studies/lensing_counterterms_validation.py \
        --part scan \
        --output projects/des_3pcf/tests/studies/results/lensing_counterterms_scan.json

The record keeps every number the study page
tests/studies/lensing_counterterms_validation.md quotes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ARCMIN = np.pi / (180.0 * 60.0)
CUTOFFS = (0.3, 0.5, 1.0)
CHI_STARS = (400.0, 600.0, 900.0)
# Templates of the cumulative orders N = 3, 4, 5 of the expansion: the
# first one, the first three and all six.
ORDER_COUNTS = (1, 3, 6)


def physics_model(
    ci,  # compiled interface module
    like,  # evaluated joint_shear likelihood
    sources,  # n(z) of every bin on like.source_z [bin, nz]
):
    """Build the Map3 physics model of the likelihood's point for sources.

    The call repeats the one of set_source_related in
    likelihood/_cosmolike_prototype_base.py with another source table, so
    the study can change the n(z) without a dataset file.

    Returns:
      ci.production.PhysicsModelWithBispectrum.
    """
    normalization = like.baseline.get("metadata", {}).get(
        "linear_power_normalization",
        1.0,
    )
    settings = ci.accuracy_model_settings(
        accuracy=like.accuracy,
        kernel_nz=like.kernel_nz,
        table_boost=like.table_boost,
        fit_nz=like.fit_nz,
    )
    return ci.production.PhysicsModelWithBispectrum(
        k=10.0**like.log10k_interp_2D,
        p_linear0=like.p_linear[0] * normalization,
        z=like.z_interp_2D,
        p_nonlinear=like.p_nonlinear,
        chi=like.chi,
        dz_dchi=like.dz_dchi,
        growth=like.growth,
        sources=sources,
        source_z=like.source_z,
        los_z=like.los_z,
        omega_m=float(like.omega_m_z[0]),
        omega_m_z=like.omega_m_z,
        sigma8=like.sigma8,
        baseline=like.baseline["native"],
        kernel_nz=settings["kernel_nz"],
        table_boost=settings["table_boost"],
        fit_nz=settings["fit_nz"],
        source_readers=False,
        feedback=like.feedback,
    )


def aperture_plan(
    ci,  # compiled interface module
    like,  # evaluated joint_shear likelihood (remaining plan settings)
    triplets,  # source triplets [ntriplet, 3]
    radii_arcmin,  # aperture radii [nradius]
    theta_min_arcmin,  # first side-bin edge
    theta_max_arcmin,  # last side-bin edge
    ntheta,  # side-bin count
    phi_bins,  # opening-angle bins
    lmax,  # Legendre degree (also the azimuthal cap)
):
    """Build a transform plan with every (triplet, radius) row.

    Returns:
      (plan, bins, filters): the plan, the source triplet of every row
      [row, 3] and its three equal radii in radians [row, 3]; rows run
      over triplets first, then radii.
    """
    bins = np.repeat(
        a=np.asarray(triplets, dtype=np.int32),
        repeats=len(radii_arcmin),
        axis=0,
    )
    radius = np.tile(
        A=np.asarray(radii_arcmin) * ARCMIN,
        reps=len(triplets),
    )
    filters = np.ascontiguousarray(
        np.column_stack(
            (
                radius,
                radius,
                radius,
            ),
        ),
    )
    edges = np.geomspace(
        start=theta_min_arcmin,
        stop=theta_max_arcmin,
        num=ntheta + 1,
    )
    dphi = np.pi / phi_bins
    # The core's projection table must use the plan's Legendre degree.
    projection_settings = dict(like.projection_settings)
    projection_settings["lmax"] = lmax
    plan = ci.production.TransformPlan.for_aperture(
        bins=np.ascontiguousarray(bins),
        filters=filters,
        theta_lower=edges[:-1] * ARCMIN,
        phi=(np.arange(phi_bins) + 0.5) * dphi,
        dlnt=float(np.log(edges[1] / edges[0])),
        dphi=dphi,
        ell_min=like.map_ell_min,
        ell_max=like.map_ell_max,
        minimum_size=like.minimum_fft_size,
        lmax=lmax,
        mmax=lmax,
        nmu=max(like.map_nmu, 2 * lmax),
        transform_options=like.transform_options,
        projection_mode="prepared",
        projection_settings=projection_settings,
        projection_batch_size=like.projection_batch_size,
        accuracy=like.accuracy,
    )
    return plan, np.ascontiguousarray(bins), filters


def template_scan(
    ci,  # compiled interface module
    like,  # evaluated joint_shear likelihood
    model,  # Map3 physics model
    sources,  # n(z) of the model [bin, nz]
    plan,  # transform plan
    bins,  # source triplet per row [row, 3]
    filters,  # radii per row [row, 3]
    lmax,  # Legendre degree of the plan
    table,  # low-redshift bispectrum table
    table_chi,  # distance at the table redshifts
    nmu,  # Legendre nodes in mu
):
    """Compute the full rows, the IR and UV rows and the template rows.

    Returns:
      dictionary with full [row], core [row] (the core's own projection),
      ir and uv [cutoff, row], templates [cutoff, chi*, 6, radius] and
      template_rows [cutoff, chi*, 6, row] (unit amplitude, pure lensing).
    """
    ell = np.array(plan.ell)
    weights_real = np.array(plan.weights_real)
    weights_imag = np.array(plan.weights_imag)
    lensing = dict(like.ia)
    for key in ("a1", "eta1", "a2", "eta2", "bta", "ct"):
        lensing[key] = 0.0
    nbin = sources.shape[0]
    no_calibration = np.zeros(nbin)
    nrow = bins.shape[0]
    result = {
        "ir": np.zeros((len(CUTOFFS), nrow)),
        "uv": np.zeros((len(CUTOFFS), nrow)),
        "templates": np.zeros((len(CUTOFFS), len(CHI_STARS), 6,
                               weights_real.shape[0])),
        "template_rows": np.zeros((len(CUTOFFS), len(CHI_STARS), 6, nrow)),
    }
    result["core"] = np.array(
        plan.aperture_vector(
            model=model,
            ia=lensing,
            calibration=no_calibration,
        ),
    )
    for i in range(len(CUTOFFS)):
        for j in range(len(CHI_STARS)):
            ci.init_lensing_counterterms(
                cutoff=CUTOFFS[i],
                chi_star=CHI_STARS[j],
                dlnchi=like.lensing_counterterm_dlnchi,
                dlnell=like.lensing_counterterm_dlnell,
                nmu=nmu,
                lmax=lmax,
            )
            result["templates"][i, j] = ci.lensing_counterterm_templates(
                plan=plan,
                weights_real=weights_real,
                weights_imag=weights_imag,
                ell=ell,
                lmax=lmax,
                nfilter=weights_real.shape[0],
                table=table,
                chi=table_chi,
            )
            result["template_rows"][i, j] = ci.lensing_counterterm_template_rows(
                templates=result["templates"][i, j],
                bins=bins,
                filters=filters,
                z=like.z_interp_2D,
                chi=like.chi,
                source_z=like.source_z,
                sources=sources,
                omega_m=float(like.omega_m_z[0]),
                calibration=no_calibration,
            )
            print(f"templates: cutoff {CUTOFFS[i]}, chi* {CHI_STARS[j]}",
                  flush=True)
        parts = ["ir", "uv"]
        if 0 == i:
            parts.append("all")
        for part in parts:
            rows = ci.lensing_counterterm_cut_rows(
                plan=plan,
                weights_real=weights_real,
                weights_imag=weights_imag,
                ell=ell,
                lmax=lmax,
                model=model,
                ia=lensing,
                bins=bins,
                filters=filters,
                calibration=no_calibration,
                part=part,
            )
            if "all" == part:
                result["full"] = np.array(rows)
            else:
                result[part][i] = rows
            print(f"rows: cutoff {CUTOFFS[i]}, part {part}", flush=True)
    return result


def first_usable_radius(
    error,  # |templates - UV|/full per source triplet and radius [ntriplet, nradius]
    radii_arcmin,  # aperture radii, increasing [nradius]
    tolerance,  # row acceptance threshold
):
    """Smallest radius from which each triplet passes the tolerance.

    A triplet is usable from radius R when error < tolerance at R and at
    every larger radius.

    Returns:
      dictionary with the smallest, median and largest first usable radius
      over the triplets that have one, and the number that have none.
    """
    nradius = len(radii_arcmin)
    first = []
    for triplet in range(error.shape[0]):
        failing = np.flatnonzero(error[triplet] >= tolerance)
        if 0 == failing.size:
            first.append(float(radii_arcmin[0]))
        elif failing[-1] + 1 < nradius:
            first.append(float(radii_arcmin[failing[-1] + 1]))
        else:
            first.append(None)
    passing = []
    for value in first:
        if value is not None:
            passing.append(value)
    result = {
        "min": None,
        "median": None,
        "max": None,
        "triplets_never_usable": len(first) - len(passing),
    }
    if 0 < len(passing):
        result["min"] = min(passing)
        result["median"] = float(np.median(passing))
        result["max"] = max(passing)
    return result


def summary(
    scan,  # result of template_scan
    radii_arcmin,  # aperture radii [nradius]
    tolerance,  # row acceptance threshold
):
    """Reduce a scan to the numbers of the record.

    error = (sum of the first n templates - UV)/full per row, for the
    cumulative orders N = 3, 4, 5, reduced per order by
    first_usable_radius.

    Returns:
      json-ready dictionary.
    """
    nradius = len(radii_arcmin)
    full = scan["full"].reshape(-1, nradius)
    record = {
        "radii_arcmin": [float(value) for value in radii_arcmin],
        "cutoffs": list(CUTOFFS),
        "chi_stars": list(CHI_STARS),
        "orders": [3, 4, 5],
        "tolerance": tolerance,
        "full_over_core": {
            "min": float(np.min(scan["full"] / scan["core"])),
            "max": float(np.max(scan["full"] / scan["core"])),
        },
        "closure_max": [],
        "uv_share_median": [],
        "error_median": [],
        "error_max": [],
        "first_usable_radius": [],
    }
    for i in range(len(CUTOFFS)):
        closure = (scan["ir"][i] + scan["uv"][i]) / scan["full"] - 1.0
        record["closure_max"].append(float(np.max(np.abs(closure))))
        uv = scan["uv"][i].reshape(-1, nradius)
        record["uv_share_median"].append(
            [float(value) for value in np.median(uv / full, axis=0)],
        )
        medians = []
        maxima = []
        usable = []
        for j in range(len(CHI_STARS)):
            medians.append([])
            maxima.append([])
            usable.append([])
            for count in ORDER_COUNTS:
                prediction = scan["template_rows"][i, j, :count].sum(axis=0)
                error = np.abs(
                    (prediction - scan["uv"][i]).reshape(-1, nradius) / full,
                )
                medians[j].append(
                    [float(value) for value in np.median(error, axis=0)],
                )
                maxima[j].append(
                    [float(value) for value in np.max(error, axis=0)],
                )
                usable[j].append(
                    first_usable_radius(
                        error=error,
                        radii_arcmin=radii_arcmin,
                        tolerance=tolerance,
                    ),
                )
        record["error_median"].append(medians)
        record["error_max"].append(maxima)
        record["first_usable_radius"].append(usable)
    return record


def run(
    part,  # "scan" or "handout"
    output,  # json record path
    handout,  # folder of the prototype's files (part "handout")
    threads,  # OpenMP threads
):
    """Run one part of the study and write its record."""
    sys.path.insert(0, str(PROJECT / "interface"))
    sys.path.insert(0, str(PROJECT / "scripts"))
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file
    import cosmolike_des_3pcf_interface as ci
    from make_lensing_counterterms import low_redshift_table

    info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE3.yaml"))
    point = dict(info["sampler"]["evaluate"]["override"])
    info.pop("sampler")
    info.pop("output", None)
    camb = PROJECT.parents[1] / "external_modules/code/CAMB"
    info["theory"]["camb"]["path"] = str(camb)
    name = "des_3pcf.joint_shear"
    info["likelihood"][name]["lensing_counterterms"] = False
    info["likelihood"][name]["omp_threads"] = threads

    reference = None
    if "handout" == part:
        # The prototype's cosmology (its reference file records it); the
        # example samples 10^9 A_s, n_s, H0, Omega_b and Omega_m.
        reference = np.load(
            file=Path(handout) / "data/map3_lct_desy6.npz",
            allow_pickle=False,
        )
        cosmology = json.loads(str(reference["meta"]))["cosmology"]
        point["As_1e9"] = 1.0e9 * cosmology["As"]
        point["ns"] = cosmology["ns"]
        point["H0"] = 100.0 * cosmology["h"]
        point["omegab"] = cosmology["omega_b"]
        point["omegam"] = cosmology["omega_m"]
        for index in range(4):
            point["DES_DZ_S" + str(index + 1)] = 0.0
        # The prototype splits the neutrino mass over three degenerate
        # states; the example uses one.
        info["theory"]["camb"]["extra_args"]["num_massive_neutrinos"] = 3

    table, table_chi = low_redshift_table(
        info=info,
        point=point,
        zmax=0.3,
        nz=61,
    )
    with get_model(info_or_yaml_or_file=info) as model:
        model.logposterior(
            params_values=point,
            cached=False,
        )
        like = model.likelihood[name]
        ci.set_omp_threads(n=threads)
        triplets = []
        for first in range(like.source_ntomo):
            for second in range(first, like.source_ntomo):
                for third in range(second, like.source_ntomo):
                    triplets.append((first, second, third))
        if "scan" == part:
            radii = np.array(
                [
                    10.0,
                    14.0,
                    20.0,
                    28.0,
                    40.0,
                    56.0,
                    80.0,
                    113.0,
                ],
            )
            sources = np.array(like.sources)
            lmax = like.map_lmax
            nmu = like.lensing_counterterm_nmu
            plan, bins, filters = aperture_plan(
                ci=ci,
                like=like,
                triplets=triplets,
                radii_arcmin=radii,
                theta_min_arcmin=0.5,
                theta_max_arcmin=400.0,
                ntheta=30,
                phi_bins=like.phi_bins,
                lmax=lmax,
            )
        else:
            radii = np.array(reference["radii_arcmin"])
            with np.load(
                file=Path(handout) / "data/nz_desy6.npz",
                allow_pickle=False,
            ) as saved:
                sources = np.empty((saved["nz"].shape[0], like.source_z.size))
                for index in range(sources.shape[0]):
                    sources[index] = np.interp(
                        x=like.source_z,
                        xp=saved["z"],
                        fp=saved["nz"][index],
                        left=0.0,
                        right=0.0,
                    )
            lmax = 50
            nmu = 128
            plan, bins, filters = aperture_plan(
                ci=ci,
                like=like,
                triplets=triplets,
                radii_arcmin=radii,
                theta_min_arcmin=0.5,
                theta_max_arcmin=200.0,
                ntheta=25,
                phi_bins=100,
                lmax=lmax,
            )
        physical = physics_model(
            ci=ci,
            like=like,
            sources=sources,
        )
        scan = template_scan(
            ci=ci,
            like=like,
            model=physical,
            sources=sources,
            plan=plan,
            bins=bins,
            filters=filters,
            lmax=lmax,
            table=table,
            table_chi=table_chi,
            nmu=nmu,
        )
        constants = ci.lensing_counterterm_kernel_constants(
            z=like.z_interp_2D,
            chi=like.chi,
            source_z=like.source_z,
            sources=sources,
            omega_m=float(like.omega_m_z[0]),
        )
        record = summary(
            scan=scan,
            radii_arcmin=radii,
            tolerance=0.05,
        )
        record["part"] = part
        record["sigma8"] = like.sigma8
        record["omega_m"] = float(like.omega_m_z[0])
        record["kernel_amplitude"] = float(constants["A"])
        record["inverse_distance"] = [float(value) for value in constants["m"]]
        record["legendre_lmax"] = lmax
        record["nmu"] = nmu
        record["dlnchi"] = like.lensing_counterterm_dlnchi
        record["dlnell"] = like.lensing_counterterm_dlnell

    if "handout" == part:
        # Ratios to the prototype, over the radii from 5 to 80 arcmin (its
        # route suppresses the signal by a factor 10 at 120 arcmin).
        nradius = radii.size
        window = (5.0 <= radii) & (80.0 >= radii)
        ratios = {}
        ratios["A"] = record["kernel_amplitude"] / float(reference["A"])
        ratios["m"] = [
            record["inverse_distance"][index] / float(reference["m"][index])
            for index in range(4)
        ]
        quantities = {
            "full": (
                scan["full"].reshape(-1, nradius)[:, window],
                reference["M3_full"][:, window],
            ),
        }
        for i in range(len(CUTOFFS)):
            quantities["uv_" + str(CUTOFFS[i])] = (
                scan["uv"][i].reshape(-1, nradius)[:, window],
                reference["M3_uv"][i][:, window],
            )
            for j in range(len(CHI_STARS)):
                key = "lct_N5_" + str(CUTOFFS[i]) + "_" + str(int(CHI_STARS[j]))
                quantities[key] = (
                    scan["template_rows"][i, j].sum(axis=0).reshape(
                        -1, nradius)[:, window],
                    reference["M3_lct"][i, j, 2][:, window],
                )
        for key in quantities:
            ratio = quantities[key][0] / quantities[key][1]
            ratios[key] = {
                "median": float(np.median(ratio)),
                "min": float(np.min(ratio)),
                "max": float(np.max(ratio)),
            }
        # A single template changes sign along the radius, so its record is
        # the largest difference in units of the template's largest value.
        differences = []
        for i in range(len(CUTOFFS)):
            differences.append([])
            for j in range(len(CHI_STARS)):
                ours = scan["templates"][i, j][:, window]
                theirs = reference["templates"][i, j][:, window]
                scale = np.max(np.abs(theirs), axis=1)
                differences[i].append(
                    [
                        float(value)
                        for value in np.max(np.abs(ours - theirs), axis=1) / scale
                    ],
                )
        record["template_difference_to_prototype"] = differences
        record["ratio_to_prototype"] = ratios
        record["prototype_window_arcmin"] = [5.0, 80.0]
        # The same row rule applied to the prototype's own arrays, over all
        # its radii, to set beside this project's first usable radii.
        theirs = []
        for i in range(len(CUTOFFS)):
            theirs.append([])
            for j in range(len(CHI_STARS)):
                theirs[i].append([])
                for order in range(len(ORDER_COUNTS)):
                    error = np.abs(
                        (reference["M3_lct"][i, j, order] - reference["M3_uv"][i])
                        / reference["M3_full"],
                    )
                    theirs[i][j].append(
                        first_usable_radius(
                            error=error,
                            radii_arcmin=radii,
                            tolerance=0.05,
                        ),
                    )
        record["prototype_first_usable_radius"] = theirs
        # What the prototype was: its cosmology, the route its file names,
        # and the checksums of the two files read.
        meta = json.loads(str(reference["meta"]))
        record["prototype_sigma8"] = meta["cosmology"]["sigma8"]
        record["prototype_route"] = meta["route"]
        record["prototype_files_sha256"] = {}
        for file_name in ("data/map3_lct_desy6.npz", "data/nz_desy6.npz"):
            content = (Path(handout) / file_name).read_bytes()
            record["prototype_files_sha256"][file_name] = hashlib.sha256(
                content,
            ).hexdigest()

    Path(output).write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {output}")


def read_joint_covariance(
    path,  # ASCII covariance: one "row column value" line per entry
    size,  # number of data rows
):
    """Read the joint covariance of a dataset as a dense symmetric matrix.

    Returns:
      covariance [size, size].
    """
    entries = np.loadtxt(path)
    covariance = np.zeros((size, size))
    first = entries[:, 0].astype(int)
    second = entries[:, 1].astype(int)
    covariance[first, second] = entries[:, 2]
    covariance[second, first] = entries[:, 2]
    return covariance


def chi2(
    residual,  # data - model on the selected rows
    covariance,  # covariance of the selected rows
):
    """Return residual^T covariance^-1 residual."""
    solved = np.linalg.solve(
        a=covariance,
        b=residual,
    )
    return float(residual @ solved)


def switch(
    output,  # json record path
    threads,  # OpenMP threads
):
    """Run the part "switch" and write its record.

    Two Cobaya models of EXAMPLE_EVALUATE3 are evaluated at the example's
    fiducial point, lensing_counterterms off and on. The dataset's data
    vector is the standard model's own mean, so the chi2 of the counterterm
    model against it measures how far the two models are apart.
    """
    sys.path.insert(0, str(PROJECT / "interface"))
    import time

    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file
    import cosmolike_des_3pcf_interface as ci

    name = "des_3pcf.joint_shear"
    width = 0.4
    state = {}
    for mode in ("standard", "counterterms"):
        info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE3.yaml"))
        point = dict(info["sampler"]["evaluate"]["override"])
        info.pop("sampler")
        info.pop("output", None)
        camb = PROJECT.parents[1] / "external_modules/code/CAMB"
        info["theory"]["camb"]["path"] = str(camb)
        info["likelihood"][name]["omp_threads"] = threads
        info["likelihood"][name]["lensing_counterterms"] = "counterterms" == mode
        info["likelihood"][name]["lensing_counterterm_prior_width"] = width
        with get_model(info_or_yaml_or_file=info) as model:
            like = model.likelihood[name]
            model.logposterior(
                params_values=point,
                cached=False,
            )
            # time of one new point: every theory block and the likelihood
            # recompute when Omega_m moves
            start = time.time()
            model.logposterior(
                params_values=dict(point, omegam=1.01 * point["omegam"]),
                cached=False,
            )
            seconds = time.time() - start
            loglike = float(
                model.loglikes(
                    params_values=point,
                    cached=False,
                )[0][0],
            )
            state[mode] = {
                "seconds": seconds,
                "loglike": loglike,
                "vector": np.array(like.last_datavector, copy=True),
            }
            if "standard" == mode:
                continue
            # The native state holds the fiducial point: the direct IR and
            # UV rows with the point's alignment and calibration, the UV
            # rows of pure lensing, and the template rows.
            map3 = np.array(like.map_indices, copy=True)
            data = np.array(like.rows.values, copy=True)
            lensing = dict(like.ia)
            for key in ("a1", "eta1", "a2", "eta2", "bta", "ct"):
                lensing[key] = 0.0
            rows = {}
            for label, part, record in (
                ("ir", "ir", like.ia),
                ("uv", "uv", like.ia),
                ("uv_lensing", "uv", lensing),
            ):
                rows[label] = np.array(
                    ci.lensing_counterterm_cut_rows(
                        plan=like.map_engine,
                        weights_real=like.map_weights_real,
                        weights_imag=like.map_weights_imag,
                        ell=like.map_ell,
                        lmax=like.map_lmax,
                        model=like.model,
                        ia=record,
                        bins=like.map_bins,
                        filters=like.map_filters,
                        calibration=like.calibration,
                        part=part,
                    ),
                )
            templates = np.array(
                ci.lensing_counterterm_template_rows(
                    templates=like.lct_templates,
                    bins=like.map_bins,
                    filters=like.map_filters,
                    z=like.z_interp_2D,
                    chi=like.chi,
                    source_z=like.source_z,
                    sources=like.sources,
                    omega_m=float(like.omega_m_z[0]),
                    calibration=like.calibration,
                ),
            )
            # Quadrature convergence: the IR and UV rows again with every
            # quadrature size of the cut integral halved or doubled.
            ci.init_lensing_counterterms(
                cutoff=like.lct_cutoff,
                chi_star=like.lct_chi_star,
                dlnchi=0.5 * like.lensing_counterterm_dlnchi,
                dlnell=0.5 * like.lensing_counterterm_dlnell,
                nmu=2 * like.lensing_counterterm_nmu,
                lmax=like.map_lmax,
            )
            for label, part in (
                ("ir_fine", "ir"),
                ("uv_fine", "uv"),
            ):
                rows[label] = np.array(
                    ci.lensing_counterterm_cut_rows(
                        plan=like.map_engine,
                        weights_real=like.map_weights_real,
                        weights_imag=like.map_weights_imag,
                        ell=like.map_ell,
                        lmax=like.map_lmax,
                        model=like.model,
                        ia=like.ia,
                        bins=like.map_bins,
                        filters=like.map_filters,
                        calibration=like.calibration,
                        part=part,
                    ),
                )
            quadrature = {
                "lensing_counterterm_dlnchi": like.lensing_counterterm_dlnchi,
                "lensing_counterterm_dlnell": like.lensing_counterterm_dlnell,
                "lensing_counterterm_nmu": like.lensing_counterterm_nmu,
            }
            radii = like.map_filters[:, 0] / ARCMIN
            cutoff = like.lct_cutoff
            chi_star = like.lct_chi_star
            dataset = like.data_file

    saved = json.loads(
        (PROJECT / "data/des_y3_lensing_counterterms.json").read_text(),
    )
    row_mask = np.array(saved["row_mask"])
    fiducial_rows = np.array(saved["fiducial_rows"])
    size = data.size
    covariance = read_joint_covariance(
        path=PROJECT / "data/des_y3_joint.cov",
        size=size,
    )
    marginalized = covariance.copy()
    for template in fiducial_rows:
        marginalized[np.ix_(map3, map3)] += width**2 * np.outer(
            a=template,
            b=template,
        )
    keep = np.ones(size, dtype=bool)
    keep[map3[0 == row_mask]] = False
    kept_map = 1 == row_mask
    sigma = np.sqrt(np.diag(covariance))[map3]

    standard = state["standard"]["vector"]
    counterterms = state["counterterms"]["vector"]
    difference = counterterms - standard
    record = {
        "part": "switch",
        "dataset": dataset,
        "cutoff": cutoff,
        "chi_star": chi_star,
        "prior_width": width,
        "rows_total": int(size),
        "map3_rows": int(map3.size),
        "map3_rows_kept": int(kept_map.sum()),
        "threads": threads,
        "seconds_per_point": {
            "standard": state["standard"]["seconds"],
            "counterterms": state["counterterms"]["seconds"],
        },
        "loglike": {
            "standard": state["standard"]["loglike"],
            "counterterms": state["counterterms"]["loglike"],
        },
        "standard_chi2_of_own_data": chi2(
            residual=data - standard,
            covariance=covariance,
        ),
        "xi_rows_max_relative_difference": float(
            np.max(
                np.abs(
                    np.delete(
                        arr=difference / standard,
                        obj=map3,
                    ),
                ),
            ),
        ),
        "counterterms_minus_standard": {
            "chi2_kept_rows": chi2(
                residual=difference[keep],
                covariance=covariance[np.ix_(keep, keep)],
            ),
            "chi2_kept_rows_marginalized": chi2(
                residual=difference[keep],
                covariance=marginalized[np.ix_(keep, keep)],
            ),
            "max_abs_over_sigma_kept": float(
                np.max(np.abs(difference[map3] / sigma)[kept_map]),
            ),
        },
        "quadrature": quadrature,
        "quadrature_convergence": {},
        "per_radius": [],
        "wrong_small_scales": [],
    }
    direct = rows["ir"] + rows["uv"]
    # change of the kept rows, in units of the full row, when the
    # quadrature is refined
    for label in ("ir", "uv"):
        change = np.abs((rows[label + "_fine"] - rows[label]) / direct)[kept_map]
        record["quadrature_convergence"][label + "_max_change"] = float(change.max())
    for radius in np.unique(radii):
        selected = kept_map & (radii == radius)
        entry = {
            "radius_arcmin": float(radius),
            "rows_kept": int(selected.sum()),
        }
        if 0 < selected.sum():
            ratio = (counterterms[map3] / standard[map3])[selected]
            route = (direct / standard[map3])[selected]
            residual = np.abs(
                (templates.sum(axis=0) - rows["uv_lensing"]) / direct,
            )[selected]
            alignment = np.abs((rows["uv"] - rows["uv_lensing"]) / direct)[selected]
            entry["counterterms_over_standard"] = [
                float(ratio.min()),
                float(np.median(ratio)),
                float(ratio.max()),
            ]
            entry["direct_integral_over_standard"] = [
                float(route.min()),
                float(np.median(route)),
                float(route.max()),
            ]
            entry["template_error_max"] = float(residual.max())
            entry["uv_alignment_share_max"] = float(alignment.max())
            entry["uv_share_median"] = float(np.median((rows["uv"] / direct)[selected]))
        record["per_radius"].append(entry)

    # Data with a wrong small-scale signal: the UV part of every Map3 row
    # times s, the xi rows unchanged. "standard" keeps IR + UV as its
    # model; "counterterms" has IR + templates with free amplitudes.
    kept_rows = map3[kept_map]
    block = covariance[np.ix_(kept_rows, kept_rows)]
    block_marginalized = marginalized[np.ix_(kept_rows, kept_rows)]
    design = templates[:, kept_map].T
    for scale in (0.5, 0.8, 1.2):
        truth = rows["ir"] + scale * rows["uv"]
        standard_residual = (truth - direct)[kept_map]
        counterterm_residual = (truth - rows["ir"] - templates.sum(axis=0))[kept_map]
        # generalized least squares for the six amplitudes (no prior)
        weighted = np.linalg.solve(
            a=block,
            b=design,
        )
        shift = np.linalg.lstsq(
            a=design.T @ weighted,
            b=weighted.T @ counterterm_residual,
            rcond=None,
        )[0]
        record["wrong_small_scales"].append(
            {
                "uv_scale": scale,
                "chi2_standard": chi2(
                    residual=standard_residual,
                    covariance=block,
                ),
                "chi2_counterterms_marginalized": chi2(
                    residual=counterterm_residual,
                    covariance=block_marginalized,
                ),
                "chi2_counterterms_free": chi2(
                    residual=counterterm_residual - design @ shift,
                    covariance=block,
                ),
            },
        )
    Path(output).write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {output}")


def source_grid(
    output,  # json record path
    threads,  # OpenMP threads
):
    """Run the part "grid" and write its record.

    m_a = <1/chi>_a weights the source n(z) by 1/chi, so it is sensitive to
    the n(z) close to the observer. A negative photo-z shift moves sources
    there, and the likelihood sets n(0) = 0 on its source grid. The record
    holds m_a for the shipped source_nz and for 2 source_nz - 1 nodes, with
    every DES_DZ_S at 0 and at -0.018 (the prior width of the first bin).
    """
    sys.path.insert(0, str(PROJECT / "interface"))
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file
    import cosmolike_des_3pcf_interface as ci

    name = "des_3pcf.joint_shear"
    record = {
        "part": "grid",
        "shifts": [0.0, -0.018],
        "source_nz": [],
        "inverse_distance": [],
    }
    shipped = yaml_load_file(str(PROJECT / "likelihood/joint_shear.yaml"))["source_nz"]
    for nodes in (shipped, 2 * shipped - 1):
        info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE3.yaml"))
        point = dict(info["sampler"]["evaluate"]["override"])
        info.pop("sampler")
        info.pop("output", None)
        camb = PROJECT.parents[1] / "external_modules/code/CAMB"
        info["theory"]["camb"]["path"] = str(camb)
        info["likelihood"][name]["lensing_counterterms"] = False
        info["likelihood"][name]["omp_threads"] = threads
        info["likelihood"][name]["source_nz"] = nodes
        record["source_nz"].append(nodes)
        record["inverse_distance"].append([])
        with get_model(info_or_yaml_or_file=info) as model:
            like = model.likelihood[name]
            for shift in record["shifts"]:
                shifted = dict(point)
                for index in range(4):
                    shifted["DES_DZ_S" + str(index + 1)] = shift
                model.logposterior(
                    params_values=shifted,
                    cached=False,
                )
                constants = ci.lensing_counterterm_kernel_constants(
                    z=like.z_interp_2D,
                    chi=like.chi,
                    source_z=like.source_z,
                    sources=np.array(like.sources),
                    omega_m=float(like.omega_m_z[0]),
                )
                record["inverse_distance"][-1].append(
                    [float(value) for value in constants["m"]],
                )
    # relative change of m_a when the node count doubles, per shift and bin
    coarse = np.array(record["inverse_distance"][0])
    fine = np.array(record["inverse_distance"][1])
    record["relative_change_with_grid"] = (fine / coarse - 1.0).tolist()
    Path(output).write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {output}")


if "__main__" == __name__:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--part",
        choices=("scan", "handout", "switch", "grid"),
        required=True,
        help="which configuration to run",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="json record to write",
    )
    parser.add_argument(
        "--handout",
        default=None,
        help="folder of the prototype's files (part handout)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="OpenMP threads",
    )
    arguments = parser.parse_args()
    if "handout" == arguments.part and arguments.handout is None:
        parser.error("--part handout needs --handout <folder>")
    if "grid" == arguments.part:
        source_grid(
            output=arguments.output,
            threads=arguments.threads,
        )
    elif "switch" == arguments.part:
        switch(
            output=arguments.output,
            threads=arguments.threads,
        )
    else:
        run(
            part=arguments.part,
            output=arguments.output,
            handout=arguments.handout,
            threads=arguments.threads,
        )
