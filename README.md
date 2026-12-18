# Table of contents <a name="table_of_contents"></a>

1. [Overview](#overview)
2. [Running the first example](#running_cosmolike_projects)
3. [The six cases](#examples)
4. [Reading path through the examples](#reading_path)
5. [Sampling: the EMUL2 examples](#sampling)
    1. [Running the EMUL2 examples](#emul2_running)
    2. [Nautilus proposal options](#nautilus_proposals)
    3. [Launcher options and outputs](#emul2_launcher_options)
6. [Running on an HPC cluster](#hpc)
    1. [Slurm submission file](#hpc_slurm)
7. [Rerunning the published DES Y3 analysis](#published_rerun)
8. [Baryonic feedback](#feedback)
9. [Intrinsic alignments: NLA, TATT and velocity shear](#intrinsic_alignments)
10. [Lensing counterterms for the Map3 rows](#lensing_counterterms)
    1. [Running with and without the counterterms](#lensing_counterterms_running)
    2. [Sampling the amplitudes](#lensing_counterterms_sampling)
    3. [Writing a counterterm file](#lensing_counterterms_file)
11. [Running Fisher](#fisher)
12. [Unit tests](#unit_tests)
13. [Computing covariances](#computing_covariances)
14. [Generating and measuring the covariance maps](#covariance_maps)
15. [Exploring notebooks](#notebooks)
16. [Acknowledgements](#acknowledgements)
17. [Appendix](#appendix)
    1. [FAQ: Where are the input and output files?](#files)
    2. [FAQ: What do "fixed Gaussian" and "Percival" mean?](#percival)
    3. [FAQ: What does optional compression change?](#compression)
    4. [FAQ: Should a Fisher forecast carry the Hartlap and Dodelson-Schneider factors?](#covariance_factors)
        1. [The factors and their formulas](#covariance_factors_formulas)
        2. [The factors for the DES Y3 data vectors](#covariance_factors_values)
        3. [Which factor the published analysis and these forecasts use](#covariance_factors_usage)
    5. [FAQ: How does the theory interface supply the bispectrum?](#theory)
    6. [FAQ: Which accuracy settings are available?](#accuracy)
    7. [FAQ: How do the included Y3 products relate to the published analysis?](#estimator)
    8. [FAQ: How do I compare against the original codes?](#comparison)

# Overview <a name="overview"></a> <a name="purpose"></a>

This project contains the Cocoa likelihood for a joint cosmic-shear data
vector from the Dark Energy Survey (DES) Y3 release: the two-point
correlations $`\xi_\pm`$ (400 rows) and the third-order aperture moments
$`\langle M_{\rm ap}^3\rangle`$ (80 rows). The aperture moments measure the
skewness of the shear field through a compensated angular filter, so they
respond to parameter combinations that look similar in two-point data
alone. The joint covariance determines how much independent information the
third-order rows add.

The inputs are the released DES Y3 products bundled under `data/`
([input guide](data/README.md)). The method follows the
[fast-modeling paper](https://arxiv.org/abs/2407.01798) and the
[Y3 methods paper](https://arxiv.org/abs/2503.03964). The examples
demonstrate calculations; matching a published posterior also requires
matching its estimator, selection, priors and covariance treatment
([paper comparison](#estimator)).

Each case number names one analysis configuration (data, intrinsic-alignment
model, likelihood, row selection) and selects, through that one number, an
evaluate YAML, an MCMC YAML and a Nautilus launcher. The
[case table](#examples) lists all six.

# Running the first example <a name="running_cosmolike_projects"></a> <a name="build"></a> <a name="evaluate"></a>

`setup_cocoa.sh` and `compile_cocoa.sh` install and compile the cosmolike
projects selected in `set_installation_options.sh`. A commented
`IGNORE_COSMOLIKE_*_CODE` key enables a project; this project and TreeCorr
(used by the [map campaign](#covariance_maps)) ship enabled.

    [Adapted from Cocoa/set_installation_options.sh shell script]
    #export IGNORE_TREECORR_CODE=1
    (...)
    #export IGNORE_COSMOLIKE_DES_3PCF_CODE=1
    (...)
    export DES_3PCF_URL="https://github.com/SBU-COSMOLIKE/cocoa_des_3pcf.git"
    export DES_3PCF_NAME="des_3pcf"
    export DES_3PCF_GIT_BRANCH="main"

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

**Step :one:**: Activate Cocoa.

```bash
source start_cocoa.sh
```

> [!NOTE]
> To recompile only this project, there is no need to rerun the Cocoa
> general scripts; run
>
>     source ./projects/des_3pcf/scripts/compile_des_3pcf.sh

**Step :two:**: Select the number of OpenMP cores (the commands below set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: Run one model evaluation. Case 3 computes the joint data
vector at the same fiducial point its synthetic data were generated at, so
one evaluation checks the installation ([case table](#examples)).

> [!Warning]
> (Linux only) In some HPC nodes, `numa` can cause you problems. If that is
> the case, replace `numa` with `slot`.

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/des_3pcf/EXAMPLE_EVALUATE3.yaml -f

  - macOS (arm)

        mpirun -n 1 --oversubscribe \
          cobaya-run ./projects/des_3pcf/EXAMPLE_EVALUATE3.yaml -f

The theory blocks run CAMB (the evaluate examples) or the trained
emulators (the EMUL2 sampler examples, [sampling](#sampling)) and the
BiHalofit matter bispectrum through Cobaya ([theory FAQ](#theory)); no
separate theory-table preparation command exists. The likelihood's `omp_threads` key in
`likelihood/joint_shear.yaml` sets the OpenMP workers of each likelihood
evaluation (the examples ship 1).

# The six cases <a name="examples"></a>

Each case number selects one analysis. `EXAMPLE_EVALUATE<n>.yaml`
(CAMB) and the EMUL2 sampler set of case `n` --
`mcmc/EXAMPLE_EMUL2_MCMC<n>.yaml`, `mcmc/EXAMPLE_EMUL2_NAUTILUS<n>.py`,
`min/EXAMPLE_EMUL2_MINIMIZE<n>.py`, `prof/EXAMPLE_EMUL2_PROFILE<n>.py`
and `post/EXAMPLE_POST<n>.yaml` -- share the data, covariance and priors
of that case; only the sampler and the theory route change. A `_sim` suffix on a dataset name
marks inputs built on simulated or synthetic vectors. All six cases read
the supplied simulation-estimated joint covariance, including its
two-/three-point cross terms.

The examples use one massive neutrino with a total mass of 0.06 eV.
Saved predictions and emulator Fisher results made with three neutrino
species keep those settings; a comparison with these examples needs the
predictions and Fisher derivatives recomputed with one massive neutrino.

| Case | Data | IA model | Likelihood | Dataset and example files |
|---|---|---|---|---|
| 1 | Observed (unblinded) Y3 measurements | NLA | [Percival](#percival) + MOPED | `des_y3_joint1.dataset`; `EXAMPLE_EVALUATE1.yaml`, `mcmc/EXAMPLE_EMUL2_MCMC1.yaml`, `mcmc/EXAMPLE_EMUL2_NAUTILUS1.py` |
| 2 | Observed (unblinded) Y3 measurements | NLA | Fixed Gaussian | `des_y3_joint2.dataset`; `EXAMPLE_EVALUATE2.yaml`, `mcmc/EXAMPLE_EMUL2_MCMC2.yaml`, `mcmc/EXAMPLE_EMUL2_NAUTILUS2.py` |
| 3 | Synthetic NLA fiducial mean | NLA | Fixed Gaussian | `des_y3_joint3_sim.dataset`; `EXAMPLE_EVALUATE3.yaml`, `mcmc/EXAMPLE_EMUL2_MCMC3.yaml`, `mcmc/EXAMPLE_EMUL2_NAUTILUS3.py` |
| 4 | Synthetic TATT fiducial mean | TATT | Fixed Gaussian | `des_y3_joint4_sim.dataset`; `EXAMPLE_EVALUATE4.yaml`, `mcmc/EXAMPLE_EMUL2_MCMC4.yaml`, `mcmc/EXAMPLE_EMUL2_NAUTILUS4.py` |
| 5 | Synthetic TATT fiducial mean | TATT | [Percival](#percival) + MOPED (pilot) | `des_y3_joint5_sim.dataset`; `EXAMPLE_EVALUATE5.yaml`, `mcmc/EXAMPLE_EMUL2_MCMC5.yaml`, `mcmc/EXAMPLE_EMUL2_NAUTILUS5.py` |
| 6 | Observed (unblinded) Y3 measurements; case 1 with w0wa dark energy (`w` and `w0pwa` sampled) | NLA | [Percival](#percival) + MOPED | `des_y3_joint6.dataset`; `EXAMPLE_EVALUATE6.yaml`, `mcmc/EXAMPLE_EMUL2_MCMC6.yaml`, `mcmc/EXAMPLE_EMUL2_NAUTILUS6.py` |

Cases 2-4 keep all 480 rows and use a Gaussian likelihood with the
covariance treated as exact. Cases 1, 5 and 6 use the Percival likelihood,
which corrects for the finite number of simulations the covariance was
estimated from ([Percival FAQ](#percival)).

Case 1 keeps 227 of the 400 $`\xi`$ rows (the Y3 cosmic-shear scale
cuts) and all 80 Map3 rows, and the published 16-mode MOPED compression
replaces the cut $`\xi`$ rows, so 96 rows are scored, with
`mock_count = 796` and `parameter_count = 15`. Case 6 is case 1 with
w0wa dark energy; its dataset differs only by `parameter_count = 17`
(`w` and `w0pwa` sampled). Case 5 feeds all 480
rows into an independently trained pilot MOPED compression.

Cases 1 and 2 score the observed DES Y3 data. Case 1 reruns the
published analysis where the project allows it
([published rerun](#published_rerun)); case 2 keeps every row with the
fixed Gaussian. Case 3 is the first example to run: its synthetic data
were generated at the example's own fiducial point, so one evaluation
checks the installation, and [EXAMPLE_EVALUATE3.ipynb](EXAMPLE_EVALUATE3.ipynb)
is its notebook. Case 4 repeats it with TATT, and case 5 demonstrates the
Percival likelihood under compression and first needs
`chains/independent_pilot_compression.npz` from
[EXAMPLE_COMPRESSION.ipynb](EXAMPLE_COMPRESSION.ipynb)
([compression FAQ](#compression)). For power-only feedback on the
two-point rows, `des_y3_xi3_sim.dataset` keeps only the 400 $`\xi`$ rows
([baryonic feedback](#feedback)).

# Reading path through the examples <a name="reading_path"></a>

Start with one evaluation of `EXAMPLE_EVALUATE3.yaml`
([running the first example](#running_cosmolike_projects)): it checks the
installation that every later example uses.

```mermaid
flowchart TB
  A["EXAMPLE_EVALUATE3.yaml: first evaluation"] --> B["EXAMPLE_EVALUATE3.ipynb: joint vector and Fisher"]
  B --> C["EXAMPLE_FISHER_IA / _ACCURACY / _BACCO notebooks: Fisher studies"]
  C --> D["notes/: the teaching notes behind each study"]
  A --> E["mcmc/EXAMPLE_EMUL2_MCMC1-6.yaml: EMUL2 chains"]
  E --> F["mcmc/EXAMPLE_EMUL2_NAUTILUS1-6.py: nested sampling"]
  A --> G["EXAMPLE_EVALUATE_COVARIANCE.yaml: analytic covariance"]
  G --> H["covariance/compute_covariance.py: production covariance"]
  A --> I["EXAMPLE_COVARIANCE_PME / _MAPS notebooks: simulation covariance"]
  I --> J["Map generation and TreeCorr measurement on the HPC"]
```

- The numbered evaluate, MCMC and Nautilus examples share the six cases
  ([the six cases](#examples)); only the sampler changes.
- The Fisher notebooks and their teaching notes live under `notes/`
  ([exploring notebooks](#notebooks)).
- The analytic covariance needs the optional covariance build
  ([computing covariances](#computing_covariances)); the simulation route
  is the [map campaign](#covariance_maps).

# Sampling: the EMUL2 examples <a name="sampling"></a>

The EMUL2 examples sample the six cases ([the six cases](#examples))
with trained emulators in place of CAMB (`use_emulator: 2`): emulbaosn
supplies H(z) and the distances, emulmps the linear and nonlinear
matter power and sigma8(z). The emulated nonlinear model is the
mead2020 (HMcode) emulator, matched by a mead2020 CAMB baseline in
the evaluate examples. Every rank evaluates the full
BiHalofit + CosmoLike theory on the emulated inputs.

Each case has one Cobaya configuration, `mcmc/EXAMPLE_EMUL2_MCMC<n>.yaml`,
read by every launcher of that case. The launchers follow `lsst_y1`:
they import `run` from the core's `cocoa_hybrid_sampling` and pass the
project, the case number and the mode (`--help` lists the options).
`mcmc/EXAMPLE_EMUL2_NAUTILUS<n>.py` runs nested sampling,
`min/EXAMPLE_EMUL2_MINIMIZE<n>.py` annealed minimization and
`prof/EXAMPLE_EMUL2_PROFILE<n>.py` a profile likelihood;
`post/EXAMPLE_POST<n>.yaml` reweights a finished EMUL2 chain to the
CAMB baseline of `EXAMPLE_EVALUATE<n>.yaml`.

## Running the EMUL2 examples <a name="emul2_running"></a>

We assume this project is compiled
([running the first example](#running_cosmolike_projects)), the Cocoa
Conda environment is active after `source start_cocoa.sh`, the shell is
Bash, and the current folder is `cocoa/Cocoa/`. The commands below use
case 3; replace the number 3 with 1, 2, 4, 5 or 6 to select another case.
Each YAML writes to its own `chains/` prefix.

**Step :one:**: Select the number of OpenMP cores (the commands below set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: Choose one of the four operations below. Each labelled
command is one alternative; copy only the chosen block.

- **Check the pipeline without sampling** (one seeded draw from the
  reference distributions of the MCMC YAML, not the fiducial; add
  `--fiducial ./projects/des_3pcf/EXAMPLE_EVALUATE3.yaml` to evaluate the
  fiducial point of the case):

      python ./projects/des_3pcf/mcmc/EXAMPLE_EMUL2_NAUTILUS3.py --check

- **Run MCMC (Metropolis-Hastings algorithm; one chain per MPI rank)**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 4 --oversubscribe --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          cobaya-run ./projects/des_3pcf/mcmc/EXAMPLE_EMUL2_MCMC3.yaml -f

  - macOS (arm)

        mpirun -n 4 --oversubscribe \
          cobaya-run ./projects/des_3pcf/mcmc/EXAMPLE_EMUL2_MCMC3.yaml -f

- **Run Nautilus with an explicit budget (one rank coordinates the pool;
  the remaining ranks evaluate separate models)**:

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 90 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
          -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
          -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS --mca mpi_yield_when_idle 1 \
          --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
          --bind-to core:overload-allowed --report-bindings \
          --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
          python ./projects/des_3pcf/mcmc/EXAMPLE_EMUL2_NAUTILUS3.py --nlive 1000 --neff 15000

  - macOS (arm)

        mpirun -n 12 --oversubscribe \
          python ./projects/des_3pcf/mcmc/EXAMPLE_EMUL2_NAUTILUS3.py --nlive 1000 --neff 15000

- **Minimize, profile or reweight to CAMB** (the profile needs a
  minimization record; the post-processing needs a finished chain):

      python ./projects/des_3pcf/min/EXAMPLE_EMUL2_MINIMIZE3.py --check
      python ./projects/des_3pcf/prof/EXAMPLE_EMUL2_PROFILE3.py --check
      cobaya-run ./projects/des_3pcf/post/EXAMPLE_POST3.yaml

  Replace `--check` with the production options each `--help` lists.

## Nautilus proposal options <a name="nautilus_proposals"></a>

> [!Warning]
> A Nautilus proposal is a candidate parameter point. Nautilus can reject
> proposals before evaluating the likelihood. These rejections can dominate
> runtime when sampling many parameters and leave the evaluation count flat.
>
> For roughly 50 or more sampled parameters (`N_dim`), the original paper
> cautions that “we do not expect the current version of nautilus to work well”.
> The paper tested version 0.7 and describes a practical limit that depends
> on the likelihood. [Original Nautilus paper, §5.3](https://arxiv.org/html/2306.16923v1#S5.SS3)
>
> - `--split-threshold 20` is an example below the default of `100`.
>   Nautilus tries more subdivisions of its proposal region, which can reduce
>   wasted draws. Tighter regions can miss parts of the posterior. Check
>   convergence and compare posterior estimates across independent runs.
> - `--parallel-sampler` lets MPI workers train proposal networks and draw
>   proposals between batches of likelihood evaluations.
>
> `--resume` inherits these options unless explicitly overridden, and
> restores saved bounds. The split threshold applies to newly built bounds.
> Both options control proposal generation. Nautilus checks that the
> likelihood and priors match the saved input on resume.

## Launcher options and outputs <a name="emul2_launcher_options"></a>

The rank counts are example allocations, matching the main README's
MCMC and Nautilus examples; size them to the machine. Launcher options,
one per flag:

- `--input`: select another Cobaya YAML.
- `--outroot`: change the chain basename.
- `--root`: select the directory containing `chains/`.
- `--nlive`: set the number of live points.
- `--neff`: set the target number of effective posterior samples, 15,000
  by default: the number of equal-weight samples that carry as much
  information as the weighted draws.
- `--maxfeval`: set the likelihood-evaluation budget, 5,000,000 by
  default.

Outputs are GetDist `.1.txt` rows and `.paramnames`, an HDF5 checkpoint,
and a YAML record with the evidence and convergence status. Use an unused
`--outroot` for a new run. Use `--resume` at the same prefix to continue
a matching unfinished checkpoint.

# Running on an HPC cluster <a name="hpc"></a>

A **node** is one physical computer of
the cluster. An **MPI rank** is one running copy of the program; ranks
exchange messages and can sit on different nodes. Cobaya MCMC runs one
chain per rank, and the Nautilus pool reserves one rank as coordinator.
An **OpenMP thread** is a worker inside one rank, sharing that rank's
memory: `OMP_NUM_THREADS` sets how many cores each rank uses for one
likelihood evaluation.

> [!NOTE]
> **Running on more than one node.**
>
> 1. **Network interface.** TCP must use an interface routable between compute
>    nodes. The exclusion list tested on the University of Arizona (UofA) cluster is
>    `--mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0`; adapt it to the cluster.
>    On the tested UofA nodes this leaves `enp1s0f1np1` available.
>    Before launching, run `unset OMPI_MCA_btl_tcp_if_include` so an
>    inherited inclusion list cannot conflict with the explicit exclusion.
>    Keep `ib0` if routable IP-over-InfiniBand is the intended network. These
>    examples exchange parameter vectors and scalar scores, so communication
>    volume is small; actual scaling still depends on the machine.
> 2. **Environment.** Remote ranks need the same Cocoa paths and libraries:
>    `ROOTDIR`, `PATH`, `LD_LIBRARY_PATH`, `PYTHONPATH`, `CONDA_PREFIX`, OpenMP
>    and BLAS settings, and `CLIK_PATH`/`CLIK_DATA`/`CLIK_PLUGIN` when used.
>    Slurm normally exports the submitting environment (`--export=ALL`).
>    Explicit `-x` options also forward these variables with SSH launchers.
>    Activate Cocoa before launching; build/download flags do not replace
>    runtime paths. All nodes must see the same files at the same paths.
> 3. **Slurm geometry.** Keep `ntasks-per-node × cpus-per-task` within the
>    allocated physical cores per node. Set `OMP_NUM_THREADS` to
>    `SLURM_CPUS_PER_TASK` and use `--map-by numa:pe=${OMP_NUM_THREADS}`.
>    The minimization, profile and Nautilus pool reserves one MPI rank as
>    coordinator; the remaining ranks evaluate the model.

## Slurm submission file <a name="hpc_slurm"></a>

The submission file below holds the Slurm directives, the Cocoa
activation and the launch in one place, following the project's
`scripts/EXAMPLE_GPTG_*_UOFA.sbatch` files. Its `mpirun` line repeats the
Linux flags of the [sampling section](#sampling) plus the multi-node
forwarding options of the note above. The `--account`,
`--partition`, `--time` and node directives are site policy and are
always edited.

**Step :one:**: save the batch script below (the case-1 MCMC: four
chains, one rank each, eight OpenMP threads per rank on one node) and
submit it with `sbatch` from the activated Cocoa directory. Replace `-f`
(start fresh) with `-r` to resume a chain stopped by the wall-time limit.

```bash
#!/bin/bash
#SBATCH --job-name=D3PCF_MCMC1
#SBATCH --output=D3PCF_MCMC1-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --partition=standard
#SBATCH --account=change_me
#SBATCH --export=ALL

cd "${SLURM_SUBMIT_DIR:?Submit from the Cocoa directory}" || exit 1
# Prefer activating Cocoa before sbatch so this job inherits its environment.
if [ -z "${ROOTDIR:-}" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
    conda activate cocoa || exit 1
    source start_cocoa.sh || exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"; export OMP_PROC_BIND=close; \
export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

"${CONDA_PREFIX}"/bin/mpirun -n "${SLURM_NTASKS}" --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
  -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC \
  -x OPENBLAS_NUM_THREADS -x MKL_NUM_THREADS --mca mpi_yield_when_idle 1 \
  --mca btl_tcp_if_exclude lo,docker0,virbr0,ib0,eno1,enp1s0f0np0 \
  --bind-to core:overload-allowed --report-bindings \
  --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
  cobaya-run ./projects/des_3pcf/mcmc/EXAMPLE_EMUL2_MCMC1.yaml -f
```

**Step :two:**: for the case-1 Nautilus run, keep the same file and
change the geometry and the launch line. One rank coordinates the pool
and every other rank evaluates a separate model, so more ranks shorten
the run; size the geometry to the machine.

```bash
#SBATCH --job-name=D3PCF_NAUTILUS1
#SBATCH --output=D3PCF_NAUTILUS1-%j.out
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=24
#SBATCH --cpus-per-task=4
```

and, in place of the `cobaya-run` line,

```bash
  python ./projects/des_3pcf/mcmc/EXAMPLE_EMUL2_NAUTILUS1.py --nlive 1000 --neff 15000
```

# Rerunning the published DES Y3 analysis <a name="published_rerun"></a>

Case 1 scores the observed (unblinded) DES Y3 data with the published
setup where the project allows it: the Y3 cosmic-shear $`\xi_\pm`$ scale
cuts (227 of 400 $`\xi`$ rows, all 80 Map3 rows), the published 16-mode
MOPED compression of the cut $`\xi`$ rows ([Percival](#percival)), and the
Percival likelihood with `mock_count = 796` and `parameter_count = 15`, the 15
parameters case 1 samples (the published analysis used 16, as it also
samples $`m_\nu`$)
(`data/des_y3_joint1.dataset`).

**Step :one:**: evaluate the fiducial once, with the thread setup of
[running the first example](#running_cosmolike_projects):

    "${CONDA_PREFIX}"/bin/mpirun -n 1 --oversubscribe --mca pml ob1 --mca btl vader,tcp,self \
      --bind-to core:overload-allowed --report-bindings \
      --rank-by slot --map-by numa:pe=${OMP_NUM_THREADS} \
      cobaya-run ./projects/des_3pcf/EXAMPLE_EVALUATE1.yaml -f

**Step :two:**: sample on the cluster with the case-1 MCMC or Nautilus
batch script of the [HPC section](#hpc).

The remaining differences from the published analysis:

- **Priors (by design).** $`10^9 A_\mathrm{s}`$ is sampled with
  lsst_y1's prior and $`\sigma_8`$ is derived, against the published
  uniform $`S_8`$ prior; $`m_\nu`$ is fixed at 0.06 eV, against the
  published sampled $`m_\nu`$.
- **Bispectrum.** Exact BiHalofit, against the published neural-network
  emulator.
- **Sampler.** Cobaya MCMC and Nautilus, against the published
  MultiNest.

For the simulated-analysis check, copy `data/des_y3_joint1.dataset` and
set `data_file = des_y3_sim.datavector` in the copy: the released
simulated measurement at the CosmoGrid cosmology then replaces the
observed data under the same cuts and likelihood.

# Baryonic feedback <a name="feedback"></a>

Two optional feedback routes exist. Both keep BiHalofit enabled: it
supplies the absolute gravity-only bispectrum $`B_{\rm DMO}`$, and CAMB
supplies the common cosmology. The physics is derived in the
[feedback note](notes/baryonic_feedback/baryonic_feedback.pdf). The
published DES Y3 analysis handled baryons with scale cuts, while the DES
Y6 prescription applies BACCO responses, implemented in the `tatt` branch
of [fastnc](https://github.com/git-sunao/fastnc), which this project
cites and never runs.

## Paired BACCO responses on the joint vector <a name="paired_feedback"></a>

BACCO supplies the paired
ratios $`R_P=P_{\rm hydro}/P_{\rm DMO}`$ and
$`R_B=B_{\rm hydro}/B_{\rm DMO}`$ from compatible simulations; a power
response alone does not determine the bispectrum response.

**Step :one:**: in [EXAMPLE_EVALUATE3.yaml](EXAMPLE_EVALUATE3.yaml),
uncomment the `bacco_bispectrum` theory block.

**Step :two:**: set `external_baryon_response: true` in the likelihood
block and uncomment the five `*_baccoemu` parameters.

> [!Warning]
> The supplied fiducial point is inside the emulator's trained domain;
> before sampling, restrict the cosmological and feedback priors to that
> domain. The BACCO theory guide,
> `cosmolike_core/theory/bacco_bispectrum/README.md`, states the parameter
> bounds, the neutrino conversion and the continuation settings.

## Power-only suppression on the two-point rows <a name="power_only_feedback"></a>

The power-only feedback models of the `bfmt` theory block supply no
bispectrum response, so they apply only to a xi-only selection.

**Step :one:**: set `data_file: des_y3_xi3_sim.dataset` in the
likelihood block.

**Step :two:**: set `external_baryon_suppression: true` in the
likelihood block.

**Step :three:**: add the `bfmt` theory block with its model choice and
parameters (`external_modules/code/baryon_suppression/README.md` lists
them).

The likelihood refuses `external_baryon_suppression` while Map3 rows
are kept, and refuses it together with `external_baryon_response`.

[EXAMPLE_JOINT_FEEDBACK.ipynb](EXAMPLE_JOINT_FEEDBACK.ipynb) scans the
BACCO response on the joint mean, and
[EXAMPLE_FEEDBACK_SCENARIOS.ipynb](EXAMPLE_FEEDBACK_SCENARIOS.ipynb)
compares the installed power-only scenarios of
[configs/feedback_scenarios.yaml](configs/feedback_scenarios.yaml).

# Intrinsic alignments: NLA, TATT and velocity shear <a name="intrinsic_alignments"></a>

The $`\xi_\pm`$ rows and the Map3 rows read their alignment model from the
same `DES_` parameters, so a change of model is a change of the `params`
block of the YAML (and, in the Percival cases 1, 5 and 6, of
`parameter_count` in the `.dataset`, which must equal the number of
sampled parameters; [Percival FAQ](#percival)):

| Model | Parameter block | Where |
|---|---|---|
| NLA | `DES_A1_1`, `DES_A1_2` sampled (amplitude $`a_1`$ and redshift slope $`\eta_1`$ of the tidal alignment); `DES_A2_1`, `DES_A2_2`, `DES_BTA_1` and `DES_CT_1` fixed to 0 | cases 1, 2, 3 and 6 |
| TATT | also samples `DES_A2_1`, `DES_A2_2` (tidal torquing, $`a_2`$ and $`\eta_2`$) and `DES_BTA_1` (density weighting, $`b_{\rm TA}`$); `DES_CT_1` fixed to 0 | cases 4 and 5 |
| TATT + velocity shear | also samples `DES_CT_1` | the commented `DES_CT_1` block of every numbered YAML |

The native calculation is always the TATT one; NLA is TATT with the
quadratic amplitudes at zero.

The velocity shear is the remaining second-order operator of the
expansion,

```math
t_{ij}=\left(\frac{\partial_i\partial_j}{\nabla^2}-\frac{\delta_{ij}}{3}\right)(\theta-\delta),
\qquad C_t(z)=\texttt{DES\_CT\_1}\times C_1(z),
```

with $`\theta`$ the velocity divergence normalized to $`\delta`$ at
linear order ([TATT/velocity-shear paper](https://arxiv.org/abs/2601.09133)).
It vanishes at linear order. The Map3 rows receive its tree-level vertex
and the $`\xi_\pm`$ rows its one-loop terms (density-shape and E-mode
shape-shape; it has no B mode), both from the one value of `DES_CT_1`.
With `DES_CT_1: 0.0` no velocity-shear term is computed and both
statistics are the TATT ones.

**Step :one:**: in `EXAMPLE_EVALUATE<n>.yaml` and in
`mcmc/EXAMPLE_EMUL2_MCMC<n>.yaml`, replace the line `DES_CT_1: 0.0` with
the commented prior block below it. The Nautilus, minimizer and profile
launchers read the MCMC YAML, so they follow.

**Step :two:**: in `EXAMPLE_EVALUATE<n>.yaml`, uncomment the `DES_CT_1`
line of `sampler.evaluate.override`; it is the fiducial value.

**Step :three:** (cases 1, 5 and 6): raise `parameter_count` in
`data/des_y3_joint<n>.dataset` by one, to 16, 19 and 18; it counts the
sampled parameters ([Percival FAQ](#percival)).

**Step :four:** (Fisher): add `"DES_CT_1"` with an absolute step to the
notebook's `steps` dictionary ([running Fisher](#fisher)). The fiducial is
0, so the step cannot be a fraction of it.

> [!Warning]
> The flat prior of the commented block, from -10 to 10, is a starting
> choice and not a published one; set it before a production run.
> $`C_t`$ is in units of $`C_1`$, so every velocity-shear term carries
> $`a_1`$: where the posterior allows $`a_1 = 0`$ the data do not bound
> `DES_CT_1` and its prior does. In the TATT case the forecast of the
> [validation record](tests/VALIDATION.md#velocity_shear) finds
> `DES_CT_1` strongly degenerate with `DES_BTA_1` and `DES_A2_1`.

**One convention for both statistics.** The sampled amplitudes are those
of [Blazek et al. 2019](https://arxiv.org/abs/1708.09247) and of the
[TATT/velocity-shear paper](https://arxiv.org/abs/2601.09133): the
intrinsic shape is

```math
\gamma^I_{ij}=C_1s_{ij}+C_{1\delta}\,\delta s_{ij}
+C_2\left(s_{ik}s_{kj}-\tfrac13\delta_{ij}s^2\right)+C_t\,t_{ij},
```

with $`C_1=-a_1[(1+z)/1.62]^{\eta_1}\,0.01389\,\Omega_m/D(z)`$,
$`C_2=5a_2[(1+z)/1.62]^{\eta_2}\,0.01389\,\Omega_m/D(z)^2`$,
$`C_{1\delta}=b_{\rm TA}C_1`$ and $`C_t=\texttt{DES\_CT\_1}\times C_1`$.
The two-point core and the velocity-shear spectra use these
coefficients directly. The Map3 model builds its vertices from the
same coefficients with the paper's weights: $`2C_1`$, $`2C_2`$ and
$`2C_{1\delta}-\tfrac43C_2`$ (its Eq. 49), and $`-\tfrac45C_t`$ for the
velocity shear (above its Eq. 62). They are set in `ia_coefficients` of
the core's `cosmolike/3pcf/physics_3pcf.c`, and the likelihood passes
the sampled amplitudes to both calculations unchanged. For the
density-density-E bispectrum this gives
$`C_{1\delta}\Sigma_+P_{\rm L}P_{\rm L}`$ for the density weighting,
$`\tfrac13C_2\Sigma_+P_{\rm L}P_{\rm L}`$ for the tidal torquing and
$`-\tfrac47C_t\sin^2\!\vartheta\,P_{\rm L}P_{\rm L}`$ for the velocity
shear, the paper's Eqs. 51 and 62 ($`\vartheta`$ is the angle between
the two density wavevectors and
$`\Sigma_+=\hat k_{1x}^2-\hat k_{1y}^2+\hat k_{2x}^2-\hat k_{2y}^2`$
with the third wavevector along $`x`$; Eq. 51 writes the tidal-torquing
factor as
$`(\hat k_1\cdot\hat k_2)(\hat k_{1x}\hat k_{2x}-\hat k_{1y}\hat k_{2y})-\Sigma_+/6`$,
which equals $`\Sigma_+/3`$).
[test_ia_convention.py](tests/test_ia_convention.py) compares the Map3
model's bispectra, at the likelihood's record, with the paper's Eqs. 51,
52, 56 and 62 to 64, and the
[validation record](tests/VALIDATION.md#ia_convention) holds the
comparison with the paper's figures.

> [!Warning]
> The Map3 rows need a cosmolike core whose `ia_coefficients` builds the
> weights above, for the total and for the operator diagnostics: branch
> `lowrank_fftlog` from commit `ace4f57`. An older core builds $`C_2`$,
> $`C_{1\delta}-\tfrac23C_2`$ and $`-\tfrac25C_t`$ and gives every
> second-order Map3 term at half its size, with no error message;
> `test_ia_convention.py` fails there.

Five limits of the current implementation:

- A compression keeps the information of the parameters it was trained
  for. Before sampling `DES_CT_1` in case 5, retrain its pilot
  compression with `DES_CT_1` in the `steps` dictionary of
  [EXAMPLE_COMPRESSION.ipynb](EXAMPLE_COMPRESSION.ipynb)
  ([compression FAQ](#compression)); the published compression of
  cases 1 and 6 was built without it.
- The Map3 rows of the shipped likelihood use the side bins of the DES
  Y3 measurement (`sas_theta_min_arcmin: 0.5`,
  `sas_theta_max_arcmin: 80.0`, `sas_ntheta: 20`,
  `sas_theta_lower_cut_arcmin: 8.0`). The paper's figures integrate
  the three-point function from 0.5 to 200 arcmin in 25 bins. The
  second-order alignment terms depend on that range, so a comparison
  with the paper's figures needs the paper's bins; the
  [validation record](tests/VALIDATION.md#ia_convention) gives the
  sizes with both choices.
- Some stored results predate the vertex weights above and the
  HMCode-2020 choice of the numbered examples; they change on a rerun,
  the joint numbers at a TATT point most. They are the forecast numbers
  of the [baryonic-feedback note](notes/baryonic_feedback/baryonic_feedback.pdf)
  with the stored outputs of its notebook, and the stored outputs of
  `EXAMPLE_FISHER_ACCURACY.ipynb` and `EXAMPLE_COMPRESSION.ipynb`. The
  [aperture-mass note](notes/aperture_mass_statistic/aperture_mass_statistic.pdf),
  the [intrinsic-alignment note](notes/intrinsic_alignments/intrinsic_alignments.pdf)
  and their notebooks use the current weights.
- The one-loop spectra are built from the gravity-only linear power at
  $`z=0`$ and scaled with $`D^4`$, as the TATT spectra of the two-point
  core are; they receive no baryonic response. The projection assumes a
  flat universe, as the core's shear integrals do.
- The analytic covariance models gravitational lensing only
  ([covariance guide](covariance/README.md)), so it has no velocity-shear
  term; `EXAMPLE_EVALUATE_COVARIANCE.yaml` keeps `DES_CT_1: 0.0`.

The node counts of the one-loop integrals are the `velocity_shear_nk`,
`velocity_shear_nq` and `velocity_shear_nmu` keys of
[joint_shear.yaml](likelihood/joint_shear.yaml), and the line-of-sight
rule is the `integration_accuracy` one of the other shear terms. The
[validation record](tests/VALIDATION.md#velocity_shear) holds the
measured agreement with FAST-PT and with an independent projection, the
convergence of these settings, the run time and a Fisher forecast.

# Lensing counterterms for the Map3 rows <a name="lensing_counterterms"></a>

Map3 at small aperture radii receives a large contribution from nearby
lenses, where the measured angles correspond to wavenumbers the matter
bispectrum model does not describe well. The lensing-counterterm option
(the third-order form of the method of
[DeRose & Chen](https://arxiv.org/abs/2510.18981)) trusts the bispectrum
only on triangles with every side at or below a cutoff $`\Lambda`$. Each
Map3 row becomes

```math
\text{IR row}+\sum_{k=1}^{6}c_k\,A^3(-1)^{n_k}e_{n_k}(m_a,m_b,m_c)\,T_k .
```

- The IR row integrates the bispectrum over the triangles below the
  cutoff, through the same bispectrum, three-point function and Map3
  transform as the standard rows.
- $`T_k`$ are six fixed templates of the part above the cutoff, pushed
  through the same transform. $`A`$ and the mean inverse source distances
  $`m_a`$ follow the cosmology and the photo-z shifts of each point.
- $`c_k`$ are the nuisance amplitudes `DES_LCT_1` to `DES_LCT_6`; 1 is
  the prediction of the gravity-only bispectrum.

The xi rows do not change. The
[study page](tests/studies/lensing_counterterms_validation.md) gives the
equations, the accuracy of the templates, a comparison with a
separately written prototype and the limits of the option.

## Running with and without the counterterms <a name="lensing_counterterms_running"></a>

Cases 2, 3 and 4 carry the option in their likelihood block, off by
default.

**Step :one:**: without the counterterms, run the example as shipped
(`lensing_counterterms: false`).

**Step :two:**: with the counterterms, set

```yaml
    lensing_counterterms: true
```

in the likelihood block of the same YAML (the EVALUATE file, or the
EMUL2 MCMC file the Nautilus launcher also reads). Nothing else changes.

With the option on, the likelihood reads the file named by the
`.dataset` key `lensing_counterterm_file`. That file fixes the cutoff,
holds the templates and cuts the Map3 rows the templates do not describe.

| Setting | Shipped value | Where |
|---|---|---|
| Cutoff $`\Lambda`$ | 1 h/Mpc | [data/des_y3_lensing_counterterms.json](data/des_y3_lensing_counterterms.json) |
| Largest lens distance $`\chi_*`$ of the templates | 600 Mpc/h | the same file |
| Map3 rows kept | 51 of 80 (none at 7 arcmin) | the same file (`row_mask`) |
| Row tolerance | templates within 5 percent of the row | the same file (`metadata`) |
| Prior on each amplitude | Gaussian, mean 1, width 0.4, marginalized analytically | `lensing_counterterm_prior_width` |

At the fiducial point of case 3 the two models differ by
$`\chi^2=0.14`$ on the kept rows, and one new cosmology takes 20.3
seconds with the option against 17.5 without, on four threads
([record](tests/studies/results/lensing_counterterms_switch.json)).

> [!Warning]
> The option is refused together with a baryonic feedback option. With
> `mock_count > 0` in the `.dataset` (cases 1, 5 and 6) the analytic
> marginalization is refused, and those datasets name no counterterm
> file. The alignment terms have no template above the cutoff; the study
> page's [limits](tests/studies/lensing_counterterms_validation.md#limits)
> quantify this.

## Sampling the amplitudes <a name="lensing_counterterms_sampling"></a>

By default the six amplitudes stay at 1 and their Gaussian prior is
marginalized analytically: the covariance of the Map3 rows gains
$`\sigma^2\sum_k t_k t_k^{\mathsf T}`$, with $`t_k`$ the template rows at
the fiducial point of the file. To sample them instead:

**Step :one:**: set `lensing_counterterm_prior_width: 0.0` in the
likelihood block.

**Step :two:**: in the `params` block, replace each fixed line
`DES_LCT_k: 1.0` with a prior block like the commented one below them.

**Step :three:**: in an EVALUATE YAML, uncomment the `DES_LCT` lines of
`sampler.evaluate.override`.

Use one of the two, never both: a sampled prior together with a nonzero
width applies the prior twice. The likelihood stops a run that moves an
amplitude away from 1 while the width is nonzero.

## Writing a counterterm file <a name="lensing_counterterms_file"></a>

[scripts/make_lensing_counterterms.py](scripts/make_lensing_counterterms.py)
writes the file for the dataset of an example at the example's fiducial
point. It prints the share of each radius above the cutoff, the template
error and the rows it keeps.

```bash
python projects/des_3pcf/scripts/make_lensing_counterterms.py \
    --example EXAMPLE_EVALUATE3.yaml \
    --cutoff 1.0 \
    --chi-star 600.0 \
    --tolerance 0.05 \
    --output chains/des_y3_lensing_counterterms_test.json
```

To use the new file, copy it to `data/` and name it with
`lensing_counterterm_file` in the `.dataset`. Rerun the script after a
change of the Map3 rows, the transform settings of
[joint_shear.yaml](likelihood/joint_shear.yaml), the source $`n(z)`$ or
the theory blocks: the likelihood refuses a file written for other rows
or another transform.

# Running Fisher <a name="fisher"></a>

[EXAMPLE_EVALUATE3.ipynb](EXAMPLE_EVALUATE3.ipynb) shows the ordinary
workflow: evaluate the numbered Cobaya model, differentiate its data
vector, and call the shared Fisher functions of
`cosmolike_core/cosmolike_notebook_utils/` (section "Fisher"). Derivatives
and matrices are saved under `chains/`. The IA, accuracy and BACCO
notebooks ([exploring notebooks](#notebooks)) follow the same calling
pattern on their own questions; their unmasked, uncompressed rows match
numbered cases 3 and 4.

The covariance comes from 796 simulations, and the inverse of such a
noisy matrix overestimates the precision. The forecasts therefore pass
`simulations=796`, which multiplies each vector's Fisher matrix by its
Hartlap factor $`(N_s-n_d-2)/(N_s-1)`$: 0.496 for the 400 xi rows and 0.395
for all 480 rows. The [IA note](notes/intrinsic_alignments/intrinsic_alignments.pdf)
explains why. The accuracy notebook keeps the raw inverse on purpose,
because it compares settings rather than quoting forecast widths. Whether
the forecasts should also carry the Dodelson-Schneider widening is an open
question for the authors of the published analysis
([covariance-factors FAQ](#covariance_factors)).

# Unit tests <a name="unit_tests"></a> <a name="tests"></a>

The `tests/` folder checks the physical data-vector components, the
covariance terms, the likelihood and the drivers against stored references
and analytic formulas. [tests/README.md](tests/README.md) describes the
checks and how to run them; [optional studies](tests/studies/README.md)
hold the expensive refinement measurements and their saved records.

# Computing covariances <a name="computing_covariances"></a> <a name="covariance"></a>

The compiled calculation returns the joint analytic covariance of the
$`\xi_\pm`$ rows at the fiducial point of
[EXAMPLE_EVALUATE_COVARIANCE.yaml](EXAMPLE_EVALUATE_COVARIANCE.yaml).
[covariance/README.md](covariance/README.md) explains the optional
covariance build, the driver `covariance/compute_covariance.py`, the
physical terms and the limits; the Map3 rows are refused until a
covariance matching the finite-SAS estimator exists, which is why the
examples read the supplied simulation-estimated covariance instead. The
simulation route, which estimates the full joint matrix from synthetic
maps, is the [map campaign below](#covariance_maps).

# Generating and measuring the covariance maps <a name="covariance_maps"></a> <a name="cpu-map-generation"></a>

The simulation covariance route generates an ensemble of synthetic
DES-footprint shear maps with the point-transformed Gaussian method of
[Zhong et al.](https://arxiv.org/abs/2411.04759), then measures each map's
480-entry joint vector (400 $`\xi_\pm`$ entries and 80 third-order
aperture entries) with TreeCorr. The covariance analysis consumes only
complete vectors. The method, its calibration and its validation limits
are derived in the [map note](notes/gptg_simulations/gptg_simulations.pdf)
with its [companion notebook](notes/gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb).

Both campaign jobs run one MPI program with the same layout: rank zero
coordinates and is the only writer, every other rank owns one whole map
at a time, and each finished task is checkpointed atomically, so a job
stopped by the wall-time limit resumes by resubmission. The
[map guide](notes/covariance_from_simulations/MAPS_README.md) describes
the downloaded CosmoGrid DES Y3 maps the calibration was fitted to, and
its [campaign section](notes/covariance_from_simulations/MAPS_README.md#campaign)
holds the compute pattern, the Slurm geometry, the worked University of
Arizona examples for map generation and the TreeCorr measurement, the
shard and measurement-ID tables and the merge command.

# Exploring notebooks <a name="notebooks"></a>

We assume Cocoa and this project are installed, the Cocoa Conda
environment is active, the shell is Bash, and the current folder is
`cocoa/Cocoa/`.

> [!NOTE]
> The example notebooks load shared support functions from
> `cosmolike_core/cosmolike_notebook_utils/` through the `cnu` namespace.
> What is specific to this project lives in
> `interface/cosmolike_des_3pcf_notebook_wrappers.py`, imported as `nw`:
> the fiducial point and the $`\xi_\pm`$, Map3, data-vector, $`\chi^2`$
> and IA-component wrappers around the Cobaya likelihood.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: start Jupyter.

```bash
jupyter notebook --no-browser --port=8888
```

**Step :four:**: open the printed URL and choose a notebook below.

**Step :five:**: select **Kernel → Restart Kernel and Run All Cells**,
with the Python kernel of the activated Cocoa environment; restart the
kernel after recompiling.

| Notebook | Question addressed |
|---|---|
| [EXAMPLE_EVALUATE3.ipynb](EXAMPLE_EVALUATE3.ipynb) | What does one joint evaluation return, and how does its Fisher forecast follow? |
| [IA notebook](notes/intrinsic_alignments/EXAMPLE_FISHER_IA.ipynb) and [teaching note](notes/intrinsic_alignments/intrinsic_alignments.pdf) | How do NLA/TATT responses and joint Fisher constraints compare? |
| [Aperture-mass notebook](notes/aperture_mass_statistic/aperture_mass_statistic.ipynb) and [teaching note](notes/aperture_mass_statistic/aperture_mass_statistic.pdf) | What is the third-order aperture mass, and how are the 80 Map3 rows computed? |
| [EXAMPLE_FISHER_ACCURACY.ipynb](EXAMPLE_FISHER_ACCURACY.ipynb) | Which sampling controls and derivative steps stabilize the forecast? |
| [EXAMPLE_IA_COMPONENTS.ipynb](EXAMPLE_IA_COMPONENTS.ipynb) | How do ordered intrinsic-alignment terms enter the aperture signal? |
| [EXAMPLE_JOINT_FEEDBACK.ipynb](EXAMPLE_JOINT_FEEDBACK.ipynb) | How do separate power and bispectrum responses change the joint mean? |
| [EXAMPLE_FEEDBACK_SCENARIOS.ipynb](EXAMPLE_FEEDBACK_SCENARIOS.ipynb) | What changes among the installed Cocoa feedback scenarios? |
| [BACCO notebook](notes/baryonic_feedback/EXAMPLE_FISHER_BACCO.ipynb) and [teaching note](notes/baryonic_feedback/baryonic_feedback.pdf) | How do neutrino conversion and extrapolation affect BACCO forecasts? |
| [EXAMPLE_COMPRESSION.ipynb](EXAMPLE_COMPRESSION.ipynb) | What local information does each optional compression preserve? |
| [EXAMPLE_COVARIANCE_PME.ipynb](EXAMPLE_COVARIANCE_PME.ipynb) | How do we compute the noisy-square correction, one matrix operation at a time? |
| [EXAMPLE_COVARIANCE_MAPS.ipynb](EXAMPLE_COVARIANCE_MAPS.ipynb) | What can a bounded aperture-moment experiment establish with the downloaded maps? |
| [Comparison notebook](notes/covariance_comparison/EXAMPLE_COVARIANCE_COMPARISON.ipynb) and [note](notes/covariance_comparison/covariance_comparison.pdf) | How do the direct and precision-expansion covariances differ on the measured vectors? |
| [Map notebook](notes/gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb) and [note](notes/gptg_simulations/gptg_simulations.pdf) | How are the synthetic maps generated, measured and analyzed? |
| [EXAMPLE_COMPARE_CODES.ipynb](EXAMPLE_COMPARE_CODES.ipynb) | Which calculations agree with the original libraries? |

A saved notebook output describes its recorded inputs; editing a path
does not recompute that result.

# Acknowledgements <a name="acknowledgements"></a>

**We thank Sunao Sugiyama and Rafael C. H. Gomes for their scientific work
and for making their methods and code available. Their work is the
foundation of this three-point port.**

- Sunao Sugiyama: [fastnc](https://github.com/git-sunao/fastnc), including
  its [TATT branch](https://github.com/git-sunao/fastnc/tree/tatt), and the
  shear three-point multipole method.
- Rafael C. H. Gomes: [3pcf_integrator](https://github.com/rchgomes/3pcf_integrator),
  [desy6-3pcf](https://github.com/rchgomes/desy6-3pcf), and the joint
  two-/three-point and intrinsic-alignment analyses.

Please cite their [fast-modeling paper](https://arxiv.org/abs/2407.01798),
[Y3 methods paper](https://arxiv.org/abs/2503.03964), and
[TATT/velocity-shear paper](https://arxiv.org/abs/2601.09133) when using
these methods, alongside Cocoa/CosmoLike and the selected theory model.

We also thank Mike Jarvis for TreeCorr, Xiao Fang for the FFTLog
method, and Tim Eifler, Elisabeth Krause and the CosmoLike contributors
for the numerical framework. Aperture formulas follow
[Jarvis, Bernstein and Jain](https://arxiv.org/abs/astro-ph/0307393) and
[Schneider, Kilbinger and Lombardi](https://arxiv.org/abs/astro-ph/0308328).
Covariance methods include [Linke et al.](https://arxiv.org/abs/2212.04485)
and [Wielders et al.](https://arxiv.org/abs/2509.20443); the precision
expansion follows [Friedrich and Eifler](https://arxiv.org/abs/1703.07786).
The core credit record, `cosmolike_core/cosmolike/3pcf/CREDITS.md`,
preserves source revisions and license notices.

# Appendix <a name="appendix"></a>

## FAQ: Where are the input and output files? <a name="files"></a>

| Location | Contents |
|---|---|
| `data/` | The released FITS products, the ASCII inputs the likelihood reads, the pixel window and their provenance |
| `chains/` | Generated predictions, derivatives, compression matrices, figures and sampler results; ignored by Git |
| `tests/` | Reference predictions and recorded numerical comparisons |
| `likelihood/` | The Cobaya likelihood `des_3pcf.joint_shear`, its survey readers and YAML defaults |
| `interface/` | The compiled extension, its loader and the notebook wrappers |
| `covariance/` | The analytic covariance driver and its guide |
| `scripts/` | The compile script and the map-generation and TreeCorr production programs |

The inputs are committed; `scripts/download_y3_data.sh` re-downloads the
DES Y3 files from their public source and checks their recorded hashes,
and `scripts/convert_desy3_fits.py` rebuilds the ASCII likelihood inputs
from the released FITS files. The [input guide](data/README.md)
identifies the included files, their formats, their provenance records
and the processed demonstration source.

## FAQ: What do "fixed Gaussian" and "Percival" mean? <a name="percival"></a>

Every case reads a covariance estimated from $`N_s = 796`$ simulations, so
the covariance itself is noisy. A **fixed Gaussian** (cases 2-4) ignores
that noise: it uses $`\ln L = -\chi^2/2`$ with the covariance treated as
exact. That is fine for demonstrations, but its error bars come out too
small.

They come out too small for two reasons. The inverse of a noisy covariance
is biased high (the Hartlap correction), and the noise also scatters the
inferred parameters (the Dodelson-Schneider effect). Both are defined in
the [covariance-factors FAQ](#covariance_factors).

**Percival** (cases 1, 5 and 6) is the likelihood of
[Percival et al. 2022](https://arxiv.org/abs/2108.10402), which the
published DES Y3 analysis used. It replaces the Gaussian by a
t-distribution that accounts for the finite number of simulations:

```math
\ln L = -\frac{m}{2}\,\ln\!\left(1+\frac{\chi^2}{N_s-1}\right),\qquad
m = n_p + 2 + \frac{N_s - 1 + B\,(n_d - n_p)}{1 + B\,(n_d - n_p)},\qquad
B = \frac{N_s - n_d - 2}{(N_s - n_d - 1)(N_s - n_d - 4)},
```

with $`n_d`$ the number of data points and $`n_p`$ the number of sampled
parameters. The exponent $`m`$ is chosen so that the credible intervals
have the right frequentist coverage; both corrections above are built in,
so no separate Hartlap factor is applied.

Because $`m`$ depends on $`n_p`$, the dataset key `parameter_count` must
equal the number of sampled parameters: it changes the shape of the
likelihood, not only its normalization. The dataset keys that select the
density (`mock_count`, `parameter_count`, `compression_file`) are
documented in the [likelihood guide](likelihood/README.md#dataset).

For case 1, $`N_s = 796`$, $`n_d = 96`$ (the 16 MOPED modes of the cut
$`\xi`$ rows plus the 80 Map3 rows, see below) and $`n_p = 15`$ give
$`m = 729.33`$. Near its peak the log-likelihood curves like a Gaussian
with the covariance inflated by $`(N_s-1)/m = 1.090`$, and far from the
peak the tails are heavier. The full posterior is wider than the
curvature suggests: its variance is $`(N_s-1)/(m-n_p-2) = 1.116`$ times
the Fisher inverse built with the noisy covariance
([covariance-factors FAQ](#covariance_factors)). Without the
compression, $`n_d = 307`$ would give $`m = 513.99`$, a curvature
inflation of 1.547 and a posterior variance of 1.600. Both posterior
variances are multiples of $`\hat F_S^{-1}`$, the Fisher inverse built
with the noisy covariance at the given simulation set; averaged over
simulation sets and expressed relative to the exact-covariance Fisher
inverse, as in that FAQ's table, the noise-free Percival width is close
to 1 (1.002 at $`n_d = 96`$). These values are computed and printed by
[tests/test_compression.py](tests/test_compression.py).

**MOPED** (massively optimized parameter estimation) keeps one linear
combination of the data per parameter: 16 modes replace the 227 cut
$`\xi`$ rows, while the Map3 rows pass through unchanged. Case 1 uses
the published matrix, which `scripts/convert_desy3_fits.py` turns into
`data/des_y3_moped_compression.npz`
([input guide](data/README.md#ascii)).

The published matrix was trained on the analytic DES Y3 covariance, not
on the 796 simulations, so the Percival likelihood may treat it as
fixed. The likelihood refuses a compression file that records training
on the simulations; what training and holding $`T`$ fixed means is in
the [compression FAQ](#compression).

## FAQ: What does optional compression change? <a name="compression"></a>

Compression replaces the data and every predicted mean by $`Td`$ and
$`T\mu`$, and the covariance by $`TCT^{\mathsf T}`$. Train and then hold
$`T`$ fixed; changing it during inference changes the statistic.
[EXAMPLE_COMPRESSION.ipynb](EXAMPLE_COMPRESSION.ipynb) compares xi-only,
conditional-xi and full-joint choices and writes the matrices to `chains/`.

Case 5 reads `chains/independent_pilot_compression.npz`. Its Percival
likelihood assumes a sample covariance from independent Gaussian mocks,
independent data and an independently trained compression; it is not a
Hartlap-rescaled Gaussian and must not be combined with that correction.
The declared 796 mocks are an analysis assumption, not an established
count of independent skies.

## FAQ: Should a Fisher forecast carry the Hartlap and Dodelson-Schneider factors? <a name="covariance_factors"></a>

A covariance $`S`$ estimated from $`N_s`$ simulations is noisy, and a fit
of $`n_p`$ parameters to $`n_d`$ data points inherits that noise. Write
$`q = n_d - n_p`$ and $`\Sigma`$ for the exact covariance. Two parameter
covariances serve as references:

- $`F_\Sigma^{-1}`$, the inverse of the Fisher matrix built with the
  exact covariance $`\Sigma`$: the parameter covariance a forecast would
  read if $`\Sigma`$ were known.
- $`\hat F_S^{-1}`$, the same built with the raw inverse of the noisy
  $`S`$, with no Hartlap correction. It changes from one simulation set
  to the next.

### The factors and their formulas <a name="covariance_factors_formulas"></a>

Every variance factor below is a multiple of $`F_\Sigma^{-1}`$, averaged
over the simulation noise (and over the data, where it enters), so the
factors can be compared directly.
[tests/test_compression.py](tests/test_compression.py)
checks each formula against a seeded Monte Carlo of a linear model with
Gaussian data and a Wishart sample covariance, and prints the table below.

- **Hartlap factor** ([Hartlap et al. 2007](https://arxiv.org/abs/astro-ph/0608064)).
  The raw inverse of a noisy covariance is too large on average:
  $`\langle S^{-1}\rangle = \Sigma^{-1}/\alpha`$ with
  $`\alpha = (N_s-n_d-2)/(N_s-1)`$, so $`\alpha S^{-1}`$ is an unbiased
  precision matrix. $`\alpha`$ corrects the precision matrix; it is not
  a parameter-variance factor.
- **Mean inverse Fisher** ([Percival et al. 2022](https://arxiv.org/abs/2108.10402)).
  The variance read from the uncorrected noisy-covariance Fisher matrix
  averages to
  $`\langle\hat F_S^{-1}\rangle = \frac{N_s-q-1}{N_s-1}\,F_\Sigma^{-1}`$,
  exactly. With the Hartlap correction it is this value divided by
  $`\alpha`$, slightly above $`F_\Sigma^{-1}`$ (the ratio of the two
  columns below). Both are properties of the estimate, not a loss of
  information.
- **Best-fit scatter** (exact;
  [Taylor, Joachimi & Kitching 2013](https://arxiv.org/abs/1212.4359)).
  The noise in $`S`$ also moves the best fit from one data set to the
  next. Across data sets and simulation sets, the covariance of the
  best-fit parameters is $`\frac{N_s-2}{N_s-q-2}\,F_\Sigma^{-1}`$,
  exactly. The Hartlap factor cancels in the best fit, so this loss
  cannot be removed by correcting the precision matrix: it is a real
  loss for an analysis that uses this covariance.
- **Dodelson-Schneider factor** ([Dodelson & Schneider 2013](https://arxiv.org/abs/1304.2593)):
  $`1 + B\,q`$ with $`B = (N_s-n_d-2)/[(N_s-n_d-1)(N_s-n_d-4)]`$, the
  second-order approximation of the best-fit scatter
  ([Percival et al. 2022](https://arxiv.org/abs/2108.10402)). At 480
  rows it gives 2.486 where the exact scatter is 2.413, about 3% high.
- **Percival likelihood** ([Percival et al. 2022](https://arxiv.org/abs/2108.10402);
  see the [Percival FAQ](#percival)). For that paper's linear model, the
  posterior covariance at given data and given $`S`$ is
  $`(N_s-1+\chi^2_{\mathrm{min}})/(m-n_p-2)`$ times $`\hat F_S^{-1}`$,
  where $`\chi^2_{\mathrm{min}}`$ is the best-fit chi-squared computed
  with the raw $`S^{-1}`$, as in the Percival density; $`(N_s-1)/m`$ is
  only the curvature of the log-likelihood at its peak. Because
  $`\chi^2_{\mathrm{min}}`$ and $`\hat F_S^{-1}`$ are independent,
  averaging over the simulation noise multiplies by the
  mean-inverse-Fisher factor, which puts the two Percival columns below
  in units of $`F_\Sigma^{-1}`$ like every other factor.
  - On a noise-free vector ($`\chi^2_{\mathrm{min}} = 0`$, the case a
    Fisher forecast mimics) the width is 1.00 to 1.03 times
    $`F_\Sigma^{-1}`$: about the Hartlap-corrected Fisher width, and far
    below the real best-fit scatter.
  - The mean best-fit chi-squared is $`q\,(N_s-1)/(N_s-q-2)`$, exactly.
    At that value, the Percival posterior variance averaged over data
    and simulations matches the Dodelson-Schneider factor: the exponent
    $`m`$ is chosen to make that so.

### The factors for the DES Y3 data vectors <a name="covariance_factors_values"></a>

For $`N_s = 796`$ and $`n_p = 15`$ (the NLA case), the factors are
below. Every column except Hartlap $`\alpha`$ and the mean
$`\chi^2_{\mathrm{min}}`$ is a multiple of $`F_\Sigma^{-1}`$. The noisy
Percival column evaluates the Percival factor at the mean
$`\chi^2_{\mathrm{min}}`$ of the last column (raw $`S^{-1}`$, as above).

| data vector | $`n_d`$ | Hartlap $`\alpha`$ | Mean inverse Fisher | Best-fit scatter (exact) | Dodelson-Schneider (2nd order) | Percival, noise-free | Percival, noisy | Mean $`\chi^2_{\mathrm{min}}`$ |
|---|---|---|---|---|---|---|---|---|
| $`\xi`$, MOPED (published) | 16 | 0.979 | 0.999 | 1.001 | 1.001 | 1.000 | 1.001 | 1.0 |
| joint, MOPED (published fiducial) | 96 | 0.878 | 0.898 | 1.114 | 1.116 | 1.002 | 1.116 | 90.3 |
| $`\xi`$, all rows (these forecasts) | 400 | 0.496 | 0.516 | 1.941 | 1.980 | 1.020 | 1.980 | 748.3 |
| joint, all rows (these forecasts) | 480 | 0.395 | 0.415 | 2.413 | 2.486 | 1.030 | 2.485 | 1123.6 |

For the 480-row joint vector the Percival exponent is $`m = 337.4`$,
below $`n_d = 480`$, so no normalized Percival data density exists for
that row and the compiled likelihood refuses it
(`Percival requires m>Nd`). Its Percival entries, 1.030 and 2.485, are
the same formulas evaluated outside that range and are listed for
comparison only; the posterior over the parameters is still proper,
since $`m > n_p + 2`$. The table is printed by
[tests/test_compression.py](tests/test_compression.py),
which checks every value at the quoted precision, checks each formula
against the Monte Carlo, and checks the Percival factor against a direct
numerical integration of the t-distribution posterior; the exponent
$`m`$ comes from the same helper, `finite_simulation_factors` in
[likelihood/compression.py](likelihood/compression.py).

The factors grow with the number of data points. In the published
compressed vectors the largest is 1.116 (the Dodelson-Schneider and
noisy Percival values at $`n_d = 96`$), with every other factor within
12% of 1. In the uncompressed vectors of these forecasts, the real
best-fit scatter is 1.941 ($`\xi`$) and 2.413 (joint) times
$`F_\Sigma^{-1}`$ — about 1.86 and 2.30 times the Hartlap-corrected
Fisher variance (the mean-inverse-Fisher column divided by
$`\alpha`$) — and the noisy Percival widths reach 1.980 and 2.485. The
factors differ between $`\xi`$ and the joint vector, so they change the
joint/$`\xi`$ comparison and not only the overall widths.

### Which factor the published analysis and these forecasts use <a name="covariance_factors_usage"></a>

The published analysis quotes every constraint and every FoM gain (83%
on the simulated vector, 111% on the data) from MultiNest chains with
the Percival likelihood, each data vector with its own $`m`$
([Gomes et al. 2025a](https://arxiv.org/abs/2503.03964), Section IV.A-B;
[Gomes et al. 2025b](https://arxiv.org/abs/2508.14018), Section V.A).
It compresses the $`\xi`$ rows with MOPED precisely because, at
$`n_d = 307`$, "the Hartlap factor can be significant". Neither paper
makes a Fisher forecast or says which factor a forecast should use.

The forecasts here keep all 400 or 480 rows, where the factors are
large and differ between $`\xi`$ and the joint vector, and apply the
Hartlap factor only. With the best-fit scatter included, the
joint/$`\xi`$ FoM gain would shrink by about $`1.941/2.413 = 0.80`$
(the second-order Dodelson-Schneider values give
$`1.980/2.486 = 0.80`$ as well).

Questions for the authors:
1. Was the simulated data vector of the methods paper noise-free? If so,
   its 83% gain was measured under the smaller noise-free Percival
   widths, while the 111% on the data carries the larger noisy ones
   (the two Percival columns of the table).
2. For a forecast of uncompressed vectors with this covariance, should the
   quoted widths and FoM gains include the best-fit scatter (what an
   analysis of noisy data with this covariance would find), or only the
   Hartlap factor (the information under the true covariance)?
3. Is MOPED compression of the $`\xi`$ rows, as in the published analysis, the
   intended way to compare $`\xi`$ alone with the joint vector, rather than
   all 400 or 480 rows?

## FAQ: How does the theory interface supply the bispectrum? <a name="theory"></a>

The example YAMLs select `camb` and `bihalofit` as separate Cobaya theory
blocks, and the likelihood reads their products through Cobaya. A
replacement bispectrum producer must supply the same `matter_bispectrum`
array contract; the likelihood never runs a private CAMB or BiHalofit
calculation. The fit equations, sampling and calibration limits belong to
the theory guide, `cosmolike_core/theory/bihalofit/README.md`.

## FAQ: Which accuracy settings are available? <a name="accuracy"></a>

[EXAMPLE_FISHER_ACCURACY.ipynb](EXAMPLE_FISHER_ACCURACY.ipynb) loads a
numbered evaluate YAML, states physical parameter steps and priors, and
varies ordinary likelihood settings for each refinement. The global and
individual boosts are defined in the core accuracy reference,
`cosmolike_core/cosmolike/3pcf/README.md` (section "Accuracy controls");
the noise estimate and step conventions are in the shared Fisher guide,
`cosmolike_core/cosmolike_notebook_utils/README.md`. DES-specific
measurements are in the
[studies guide](tests/studies/README.md).

## FAQ: How do the included Y3 products relate to the published analysis? <a name="estimator"></a>

The included Y3 products have 200 $`\xi_+`$, 200 $`\xi_-`$ and 80 Map3
rows. Matching those counts does not match the published estimator, and
exact published inference also needs the original compression, scale cuts,
priors and finite-simulation likelihood.

The Y3 Map3 was measured with TreeCorr 5.1.1's LogMultipole method on 20
logarithmic side bins from 0.5 to 80 arcmin and converted to
side-angle-side (SAS) form: a SAS bin names a triangle by one bin for
each of two side lengths plus one opening-angle bin, a slice of the
angle between those two sides on $`[0, \pi]`$. The scale cut kept the 9
side bins whose lower edge is at least 8 arcmin, and the likelihood
integrates its Map3 prediction over those same 9 bins
([likelihood/joint_shear.yaml](likelihood/joint_shear.yaml)).

The conventions below, those of the released measurement, fix where
inside each bin the prediction is evaluated, so a different choice for
any of them moves the predicted rows:

- The SAS conversion used TreeCorr's `toSAS()` with
  `phi_bin_size = 0.05`, which covers $`[0, \pi]`$ with 63 opening-angle
  bins. The likelihood uses `phi_bins: 63`, evaluated at the bin centres
  on $`[0, \pi]`$.
- Each side enters at its geometric bin centre, the lower edge times
  $`e^{\Delta/2}`$ for log bin width $`\Delta`$. This is the aperture
  plan's default side rule, and the likelihood does not override it.
- The aperture integral (fastnc, building on TreeCorr's calculation)
  sums over both orderings of the two sides, $`r_1 \le r_2`$ and
  $`r_1 \ge r_2`$; the likelihood's plan integrates over all ordered
  side pairs.
- The theory kept three-point multipoles up to $`n = 100`$: the
  correlation is expanded as a Fourier series in the opening angle, and
  the cutoff $`n`$ is the largest order kept. The likelihood default
  `map_mmax: 20` and the separate Legendre cutoff `map_lmax` of the
  bispectrum expansion are converged against the published settings;
  the measurements follow this list.
- The HEALPix pixel window entered only the simulations; the theory for
  the DES Y3 catalogue measurement has none, and the likelihood applies
  none. The pixel-window comparison is in
  [EXAMPLE_COMPARE_CODES.ipynb](EXAMPLE_COMPARE_CODES.ipynb).
- All released covariances used 796 simulations; the smaller `NSIM`
  header values in the released files are typos
  ([data/README.md](data/README.md)).

The truncation measurements:
[tests/test_estimator_geometry.py](tests/test_estimator_geometry.py)
evaluates the fiducial at `map_mmax` 20 and 100 and bounds the relative
Map3 change below $`10^{-8}`$ and the covariance-weighted distance
$`d^{\mathsf T} C^{-1} d`$ of the change $`d`$ below $`10^{-12}`$. The
Legendre cutoff matters more: the same test bounds the Map3 change from
raising `map_lmax` from 20 to the published 50 at 0.26 %, with
$`d^{\mathsf T} C^{-1} d \approx 10^{-3}`$, adequate for the mean. The
Fisher derivatives are converged too:
[tests/studies/fisher_lmax_convergence.py](tests/studies/fisher_lmax_convergence.py)
recomputes them at `map_lmax = 50` for the NLA and TATT fiducials, and
every derivative column changes by at most 0.08 % in measurement-error
units, every marginalized error by at most 0.5 %, $`\sigma(S_8)`$ by
0.06 % and the two figures of merit by at most 0.14 %.

The [estimator study](tests/studies/estimator_conventions.md) records the
measurement conventions and the remaining Map3 cross-covariance sign
question; the
[paper-reproduction targets](tests/studies/paper_reproduction_targets.md)
page separates figure-level tests from inference claims.

## FAQ: How do I compare against the original codes? <a name="comparison"></a>

[EXAMPLE_COMPARE_CODES.ipynb](EXAMPLE_COMPARE_CODES.ipynb) compares this
port with saved JSON references under `tests/data_vector/` that record the
source revisions of fastnc and the Y3 aperture integrator; the project
never imports or runs those codes. Its pixel-window section reproduces the
archived HEALPix convention and checks the bundled window against
[data/pixel_window_manifest.yaml](data/pixel_window_manifest.yaml) by
hash. The likelihood applies no pixel window: the Y3 statistic is measured
from the catalogue.

For timing, `tests/benchmark_scaling.py` times the Cobaya evaluation of a
numbered example per thread count; the
[timing guide](tests/timing/README.md) gives the command, the measured
boundaries and the dated records.
