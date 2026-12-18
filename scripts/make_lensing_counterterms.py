"""Write the lensing-counterterm file of a dataset from the current model.

With `lensing_counterterms: true` the likelihood des_3pcf.joint_shear models
each Map3 row as the "IR" integral of the matter bispectrum (triangles with
every side at or below a wavenumber cutoff Lambda) plus six templates for
the rest, the "UV" part. This program computes the templates, tests them
against the UV part of the full gravity-only model, and writes the file the
`.dataset` key `lensing_counterterm_file` names:

    python scripts/make_lensing_counterterms.py \
        --example EXAMPLE_EVALUATE3.yaml \
        --cutoff 1.0 \
        --chi-star 600.0 \
        --tolerance 0.05 \
        --output data/des_y3_lensing_counterterms.json

The example yaml supplies the dataset, the theory blocks and the fiducial
point (its sampler.evaluate.override). The comment block "Lensing
counterterms for the Map3 rows" of interface/interface.cpp writes the
equations; the steps here are:

  1. Evaluate the example at its fiducial point. The likelihood then holds
     the Map3 physics model and the transform plan of the measurement.
  2. Tabulate the gravity-only matter bispectrum on a dedicated low-redshift
     grid, with one BiHalofit fit node per table redshift. The templates
     need its first and second derivative in distance at z = 0, and a
     derivative read between fit nodes is wrong.
  3. Push the six templates through the transform plan (Map3 per radius).
  4. Compute the pure-lensing Map3 rows of the full model and of its UV
     part with the same transform.
  5. Keep a row only where the templates at unit amplitude reproduce the UV
     part within `tolerance` times the full signal, at the row's radius and
     at every larger radius of the same source triplet.

Rerun it after any change to the Map3 rows of the dataset, the transform
settings of likelihood/joint_shear.yaml, the source n(z) or the theory
blocks (a few minutes on four threads).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from cobaya.model import get_model
from cobaya.yaml import yaml_load_file

PROJECT = Path(__file__).resolve().parents[1]


def low_redshift_table(
    info,  # example yaml dictionary (theory, params and prior blocks)
    point,  # fiducial values of the sampled parameters by name
    zmax,  # last redshift of the table
    nz,  # redshift count of the table and of the BiHalofit fit
):
    """Tabulate the gravity-only matter bispectrum near z = 0.

    A second Cobaya model with the example's theory blocks and no data
    (Cobaya's built-in likelihood "one") evaluates the bihalofit block on a
    redshift grid from 0 to zmax, with as many fit nodes as table nodes, so
    every table redshift is a fit node.

    Arguments:
      info  = example yaml dictionary; not modified.
      point = sampled parameter values; the DES_ nuisances are ignored.
      zmax  = last table redshift.
      nz    = table redshift count.

    Returns:
      (table, chi): the "native" dictionary of the matter_bispectrum product
      (z, logk, logu, v, log_bispectrum) and the comoving distance [Mpc/h]
      at the table redshifts.
    """
    theory = {}
    for name in info["theory"]:
        theory[name] = dict(info["theory"][name] or {})
    theory["bihalofit"]["baseline_zmax"] = zmax
    theory["bihalofit"]["baseline_nz"] = nz
    theory["bihalofit"]["background_nz"] = nz
    theory["bihalofit"]["fit_nz"] = nz
    params = {}
    for name in info["params"]:
        if not name.startswith("DES_"):
            params[name] = info["params"][name]
    low = {
        "likelihood": {"one": None},
        "theory": theory,
        "params": params,
    }
    if "prior" in info:
        low["prior"] = info["prior"]
    redshift = np.linspace(
        start=0.0,
        stop=zmax,
        num=nz,
    )
    with get_model(info_or_yaml_or_file=low) as model:
        model.add_requirements(
            {
                "matter_bispectrum": None,
                "comoving_radial_distance": {"z": redshift},
            },
        )
        values = {}
        for name in model.parameterization.sampled_params():
            values[name] = point[name]
        model.logposterior(
            params_values=values,
            cached=False,
        )
        table = dict(model.provider.get_result("matter_bispectrum")["native"])
        little_h = float(model.provider.get_param("H0")) / 100.0
        chi = model.provider.get_comoving_radial_distance(z=redshift) * little_h
    if not np.array_equal(
        a1=np.asarray(table["z"]),
        a2=redshift,
    ):
        raise ValueError(
            "The bihalofit block did not return the requested redshift grid "
            f"(0 to {zmax}, {nz} nodes); check its baseline_z options.",
        )
    # CAMB returns a distance of 1e-13 Mpc at z = 0; the fit needs exactly 0.
    chi[0] = 0.0
    return table, np.ascontiguousarray(chi)


def usable_rows(
    error,  # (templates - UV)/signal per Map3 row
    triplets,  # source triplet of every row [row, 3]
    radii,  # aperture radius of every row [row]
    tolerance,  # largest accepted |error|
):
    """Flag the rows the templates describe within the tolerance.

    A row is kept when |error| is below the tolerance at its radius and at
    every larger radius of the same source triplet: the expansion behind the
    templates improves with radius, so a row that passes below a failing
    one passes by a chance cancellation.

    Arguments:
      error     = relative template error per row.
      triplets  = source bins per row.
      radii     = aperture radius per row.
      tolerance = acceptance threshold.

    Returns:
      int64 array [row], 1 = keep, 0 = cut.
    """
    count = error.size
    keep = np.zeros(count, dtype=np.int64)
    for row in range(count):
        passed = True
        for other in range(count):
            if not np.array_equal(
                a1=triplets[other],
                a2=triplets[row],
            ):
                continue
            if radii[other] < radii[row]:
                continue
            if not abs(error[other]) < tolerance:
                passed = False
        if passed:
            keep[row] = 1
    return keep


def main(
    example,  # example yaml name inside the project directory
    cutoff,  # Lambda [h/Mpc]
    chi_star,  # largest lens distance of the templates [Mpc/h]
    tolerance,  # row acceptance threshold
    output,  # output path, relative to the project directory
    table_zmax,  # last redshift of the low-redshift bispectrum table
    table_nz,  # redshift count of that table
    threads,  # OpenMP threads
):
    """Compute the templates and the row mask and write the file.

    Arguments: the command-line options of this program (see --help).

    Side effects: writes the json file; prints one summary line per radius.
    """
    sys.path.insert(0, str(PROJECT / "interface"))
    import cosmolike_des_3pcf_interface as ci

    # Step 1: the example's model at its fiducial point; CAMB by absolute
    # path; the standard Map3 model (counterterms off).
    info = yaml_load_file(str(PROJECT / example))
    point = dict(info["sampler"]["evaluate"]["override"])
    info.pop("sampler")
    info.pop("output", None)
    if "camb" in info["theory"]:
        camb = PROJECT.parents[1] / "external_modules/code/CAMB"
        info["theory"]["camb"]["path"] = str(camb)
    name = "des_3pcf.joint_shear"
    info["likelihood"][name]["lensing_counterterms"] = False
    info["likelihood"][name]["omp_threads"] = threads

    # Step 2: the low-redshift bispectrum table.
    table, table_chi = low_redshift_table(
        info=info,
        point=point,
        zmax=table_zmax,
        nz=table_nz,
    )

    with get_model(info_or_yaml_or_file=info) as model:
        model.logposterior(
            params_values=point,
            cached=False,
        )
        like = model.likelihood[name]
        rows = like.rows.select(indices=like.map_indices)
        bins = np.ascontiguousarray(
            a=rows.bins,
            dtype=np.int32,
        )
        filters = np.ascontiguousarray(a=rows.angles)
        if not (np.all(filters[:, 0] == filters[:, 1])
                and np.all(filters[:, 0] == filters[:, 2])):
            raise ValueError(
                "The row mask orders the rows of a source triplet by radius; "
                "this dataset has rows with three different aperture radii.",
            )
        ell = np.array(like.map_engine.ell)
        weights_real = np.array(like.map_engine.weights_real)
        weights_imag = np.array(like.map_engine.weights_imag)
        ci.set_omp_threads(n=threads)
        ci.init_lensing_counterterms(
            cutoff=cutoff,
            chi_star=chi_star,
            dlnchi=like.lensing_counterterm_dlnchi,
            dlnell=like.lensing_counterterm_dlnell,
            nmu=like.lensing_counterterm_nmu,
            lmax=like.map_lmax,
        )

        # Step 3: the six templates as Map3, one column per radius.
        templates = ci.lensing_counterterm_templates(
            plan=like.map_engine,
            weights_real=weights_real,
            weights_imag=weights_imag,
            ell=ell,
            lmax=like.map_lmax,
            nfilter=weights_real.shape[0],
            table=table,
            chi=table_chi,
        )

        # Step 4: pure-lensing rows (no intrinsic alignment, no shear
        # calibration) of the full model and of its UV part.
        lensing = dict(like.ia)
        for key in ("a1", "eta1", "a2", "eta2", "bta", "ct"):
            lensing[key] = 0.0
        no_calibration = np.zeros(like.source_ntomo)
        parts = {}
        for part in ("all", "uv"):
            parts[part] = ci.lensing_counterterm_cut_rows(
                plan=like.map_engine,
                weights_real=weights_real,
                weights_imag=weights_imag,
                ell=ell,
                lmax=like.map_lmax,
                model=like.model,
                ia=lensing,
                bins=bins,
                filters=filters,
                calibration=no_calibration,
                part=part,
            )
        fiducial_rows = ci.lensing_counterterm_template_rows(
            templates=templates,
            bins=bins,
            filters=filters,
            z=like.z_interp_2D,
            chi=like.chi,
            source_z=like.source_z,
            sources=like.sources,
            omega_m=float(like.omega_m_z[0]),
            calibration=no_calibration,
        )
        constants = ci.lensing_counterterm_kernel_constants(
            z=like.z_interp_2D,
            chi=like.chi,
            source_z=like.source_z,
            sources=like.sources,
            omega_m=float(like.omega_m_z[0]),
        )
        # The likelihood options that define the bispectrum -> 3PCF -> Map3
        # transform. The templates hold only for the transform that made
        # them, so the likelihood compares this dictionary with its own
        # (initialize in likelihood/_cosmolike_prototype_base.py) and
        # refuses a file whose values differ.
        settings = {
            "sas_theta_min_arcmin": like.sas_theta_min_arcmin,
            "sas_theta_max_arcmin": like.sas_theta_max_arcmin,
            "sas_ntheta": like.sas_ntheta,
            "sas_theta_lower_cut_arcmin": like.sas_theta_lower_cut_arcmin,
            "phi_bins": like.phi_bins,
            "map_ell_min": like.map_ell_min,
            "map_ell_max": like.map_ell_max,
            "minimum_fft_size": like.minimum_fft_size,
            "map_lmax": like.map_lmax,
            "map_mmax": like.map_mmax,
            "transform_options": like.transform_options,
            "threepcf_accuracy": like.threepcf_accuracy,
        }
        quadrature = {
            "lensing_counterterm_dlnchi": like.lensing_counterterm_dlnchi,
            "lensing_counterterm_dlnell": like.lensing_counterterm_dlnell,
            "lensing_counterterm_nmu": like.lensing_counterterm_nmu,
        }
        labels = np.array(like.rows.labels[like.map_indices])

    # Step 5: the row mask.
    error = (fiducial_rows.sum(axis=0) - parts["uv"]) / parts["all"]
    radii = filters[:, 0]
    row_mask = usable_rows(
        error=error,
        triplets=bins,
        radii=radii,
        tolerance=tolerance,
    )
    arcmin = radii * 180.0 * 60.0 / np.pi
    print(f"cutoff {cutoff} h/Mpc, chi_star {chi_star} Mpc/h, "
          f"tolerance {tolerance}")
    print("radius [arcmin] | median UV/signal | "
          "median |templates - UV|/signal | rows kept")
    for radius in np.unique(arcmin):
        selected = arcmin == radius
        share = np.median(parts["uv"][selected] / parts["all"][selected])
        print(f"{radius:15.2f} | {share:16.4f} | "
              f"{np.median(np.abs(error[selected])):28.4f} | "
              f"{int(row_mask[selected].sum())} of {int(selected.sum())}")

    # Plain JSON text: Git stores it like the ASCII inputs of data/ (the
    # repository sends .npz files to LFS), and Python writes each float
    # with the shortest digits that read back to the same number.
    record = {
        "cutoff": cutoff,
        "chi_star": chi_star,
        "template_orders": [
            [0, 0],
            [1, 0],
            [1, 1],
            [2, 0],
            [2, 1],
            [2, 2],
        ],
        "templates": templates.tolist(),
        "row_labels": [str(label) for label in labels],
        "row_mask": [int(value) for value in row_mask],
        "fiducial_rows": fiducial_rows.tolist(),
        "radii_arcmin": arcmin.tolist(),
        "signal": parts["all"].tolist(),
        "small_scale": parts["uv"].tolist(),
        "settings": settings,
        "metadata": {
            "example": example,
            "fiducial_point": point,
            "tolerance": tolerance,
            "table_zmax": table_zmax,
            "table_nz": table_nz,
            "quadrature": quadrature,
            "kernel_amplitude": float(constants["A"]),
            "inverse_distance": [float(value) for value in constants["m"]],
        },
    }
    (PROJECT / output).write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {output}: {int(row_mask.sum())} of {row_mask.size} "
          "Map3 rows kept")


if "__main__" == __name__:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--example",
        default="EXAMPLE_EVALUATE3.yaml",
        help="example yaml (dataset, theory blocks and fiducial point)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        required=True,
        help="wavenumber cutoff Lambda [h/Mpc]",
    )
    parser.add_argument(
        "--chi-star",
        type=float,
        default=600.0,
        help="largest lens distance of the templates [Mpc/h]",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="largest |templates - UV|/signal of a kept row",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="output json path, relative to the project directory",
    )
    parser.add_argument(
        "--table-zmax",
        type=float,
        default=0.3,
        help="last redshift of the low-redshift bispectrum table",
    )
    parser.add_argument(
        "--table-nz",
        type=int,
        default=61,
        help="redshift count of that table and of its BiHalofit fit",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="OpenMP threads",
    )
    arguments = parser.parse_args()
    main(
        example=arguments.example,
        cutoff=arguments.cutoff,
        chi_star=arguments.chi_star,
        tolerance=arguments.tolerance,
        output=arguments.output,
        table_zmax=arguments.table_zmax,
        table_nz=arguments.table_nz,
        threads=arguments.threads,
    )
