# Quantum-Inspired Multi-Reference MIMO Detection

Python/CuPy implementation of QIMR for square Gray-QAM, with experiment scripts
and aggregate results for *Quantum-Inspired MIMO Detection via Prefix-Chain
Recursions and Multi-Reference Search*. QIMR uses prefix-chain
recursions for the energy and gradient, then searches over a population of spin
vectors with multiple local quantum annealing (LQA) trajectories per generation.

## License and citation

The [QIMR Noncommercial Academic Research License](LICENSE) covers the
original code, documentation, and simulation data in this release.
You may run and modify them for noncommercial academic research, peer
review, and reproducibility studies. You may publish your findings and
generated figures with credit to the contributors and a citation to the
release. See [CITATION.cff](CITATION.cff) for the citation details.

Commercial use and public redistribution of the materials or modified
copies require separate written permission, subject to the exceptions in
the license. For permission requests, contact the corresponding authors
of the accompanying manuscript.

## Setup

Use Python 3.12 and an NVIDIA GPU with a working CUDA runtime for detection.
Run the commands from the repository root. The following example uses a
CUDA 12.x installation.

```sh
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
python -c "import cupy as cp; print(cp.arange(4).get())"
```

Select the CuPy wheel for the CUDA installation on your machine. The archived
CDL detections used Python 3.12.11, NumPy 2.1.2, CuPy 14.1.1, and an NVIDIA
GeForce RTX 5090. Runtime and numerical results can vary across systems.

## Quick start

```sh
python experiments/test_3gpp_protocol.py
python experiments/test_sweep_results.py
python experiments/benchmark_ml_small.py --trials 2 --generations 20 --n-iter 5 --output runs/smoke/ml.csv
python experiments/benchmark_snr_16qam_32x32.py --smoke --output-dir runs/smoke/rayleigh_16qam_32
```

The two test scripts run on the CPU. The remaining commands exercise the GPU detector,
exhaustive ML, and the Rayleigh baselines with reduced workloads. Use fresh
output directories for different settings.

## Repository layout

| Path | Contents |
| --- | --- |
| `experiments/algorithm_adaptive_mutation_v1.py` | QIMR detector and prefix-chain energy and gradient |
| `experiments/H_Ising_ensemble_snr.py` | Gray-QAM mapping and synthetic Rayleigh observations |
| `experiments/benchmark_*.py` | BER, timing, robustness, sensitivity, and ablation experiments |
| `experiments/generate_3gpp_channels.py` | Sionna UMi and CDL channel-bank generation |
| `experiments/effective_rank.py` | Section IV-F effective ranks from the full 32×32 banks |
| `experiments/run_formal_cdl.py` | Independent CDL confirmation using frozen detector settings |
| `paper_results/` | Aggregate data for the paper's figures and tables |
| `tools/plot_paper_results.py` | Redraw the quantitative figures from the archived CSVs |

The detector entry point is `adaptive_mutation_detector(H, y, M, ...)`.
`H` has shape `(batch, Nr, Nt)`, `y` has shape `(batch, Nr)`, and `M` is
the square QAM order. Predictions are Gray-bit spins in `{-1, +1}`, with shape
`(batch, Nt * log2(M))`. Use the parameters below when calling the function for
the paper protocol.

## Resuming a sweep

Use one process per output directory. Repeat the same command after an
interruption. The QIMR, standalone LQA, classic, MMSE-SIC/K-best, ablation
and sensitivity sweeps check the existing manifest and matching batch
totals before skipping a condition. An unfinished condition runs again
from its first batch. Use `--rerun` to replace completed results under the
same settings without adding duplicate rows.

Use a new directory when changing the selected conditions, random seeds,
batch sizes, quick mode, detector parameters or source files. This also
applies to output directories from earlier releases without the current
manifest. The scripts refuse incompatible directories before changing the
saved configuration. The dedicated 32×32 16-QAM scripts use their own
batch checkpoints and separate `--smoke` runs.

## Reproduce the experiments

The standard search uses population 300, 500 generations, five references,
four retained parents, and 160 LQA updates per trajectory. It uses `gamma=4`,
`lr=0.34`, reference strength 1, and expected flip counts `(8, 4, 2)` over
`(300, 150, 50)` generations. The ML check uses population 96. The tuned
CDL detector uses 100 generations, 800 LQA updates, and `lr=0.08`. Standalone
LQA uses five independent starts with 80,000 updates each.

For direct use, pass the paper settings explicitly. The low-level function
has different defaults. The example assumes `H` and `y` are already available
and the `experiments` directory is on the Python import path.

```python
from algorithm_adaptive_mutation_v1 import adaptive_mutation_detector

q_hat = adaptive_mutation_detector(
    H, y, M, population_size=300, generations=500, n_iter=160,
    n_references=5, n_reproduction_parents=4, mutation_bits=(8, 4, 2),
    stage_ratio="C", gamma=4.0, lr=0.34, reference_strength=1.0,
)
```

The scripts evaluate fixed settings. The pilot TPE search and the separate
CDL-D screening process are outside the scope of this release.

### Exhaustive ML and Rayleigh fading

```sh
python experiments/benchmark_ml_small.py --output runs/exhaustive_ml.csv
python experiments/benchmark_snr_v1.py --output-dir runs/rayleigh/qimr
python experiments/benchmark_classic_detectors_snr.py --output-dir runs/rayleigh/classic
python experiments/benchmark_mmse_sic_kbest_snr.py --algorithms mmse_sic --output-dir runs/rayleigh/mmse_sic
python experiments/benchmark_pure_lqa_snr_budgetmatched_v2.py --output-dir runs/rayleigh/standalone_lqa
python experiments/benchmark_snr_16qam_32x32.py --output-dir runs/rayleigh/16qam_32x32
```

The last command covers the sixth Rayleigh configuration and evaluates all six
detectors on the same inputs. The full BER sweeps use 10,000 vectors per SNR,
in five batches of 2,000.

### Spatial correlation and CSI errors

```sh
python experiments/benchmark_robustness_v1.py --rhos 0 0.1 0.3 0.5 0.7 --nmse-db perfect --output-dir runs/spatial_correlation
python experiments/benchmark_robustness_v1.py --rhos 0 0.3 0.7 --nmse-db perfect -30 -20 -10 --output-dir runs/csi_error
```

### 3GPP UMi and CDL

Create a separate Python 3.12 environment for channel generation. In that
environment, install the CPU Torch build first and then the channel requirements.
See the included generator's `--help` for channel-bank settings.

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-3gpp.txt
python experiments/generate_3gpp_channels.py --cases mu_umi_nlos mu_umi_mixed --seed 20261020 --output-dir runs/banks/umi
python experiments/generate_3gpp_channels.py --cases su_cdl_a su_cdl_d --sizes 32 --seed 2026102901 --output-dir runs/banks/cdl
```

Switch back to the CuPy environment for detection. The CDL confirmation
evaluates both the default and the frozen tuned QIMR configurations.
Use the `long_trajectory` results for Table II.

```sh
python experiments/benchmark_3gpp_v1.py --bank-dir runs/banks/umi --output-dir runs/umi
python experiments/run_formal_cdl.py --bank-dir runs/banks/cdl --output-dir runs/cdl
python experiments/verify_formal_cdl.py --results-dir runs/cdl --bank-dir runs/banks/cdl
```

Each bank uses 10,000 evaluation channel realizations and 1,024 separate
calibration realizations. The archived banks were generated with Sionna
2.1.0, Torch 2.11.0+cpu, and NumPy 2.2.6.

### Effective rank (Section IV-F)

After generating the banks, run the following command using NumPy. It
reads each full 32×32 evaluation bank and writes the four medians to CSV.

```sh
python experiments/effective_rank.py --umi-dir runs/banks/umi --cdl-dir runs/banks/cdl --output runs/effective_rank.csv
```

Each matrix contributes one effective rank, computed from the entropy of
its normalized squared singular values. Each median covers all 10,000
evaluation matrices. This command also works with existing banks because
it recomputes the ranks from `H` and ignores cached diagnostic medians.
Compare the output with [the archived values](paper_results/effective_rank.csv).

### Sensitivity and ablation

```sh
python experiments/benchmark_sensitivity_v1.py --study K --output-dir runs/sensitivity/K
python experiments/benchmark_sensitivity_v1.py --study R --output-dir runs/sensitivity/R
python experiments/benchmark_sensitivity_v1.py --study schedule --output-dir runs/sensitivity/schedule
python experiments/benchmark_sensitivity_v1.py --study mutation --output-dir runs/sensitivity/mutation
python experiments/benchmark_ablation_v1.py --output-dir runs/ablation
python experiments/benchmark_parameters_16qam_32x32.py --output-dir runs/parameters_16qam_32x32
```

Use the last command to add the tenth operating point at 32×32 16-QAM and
20 dB. It evaluates identical configurations once and reuses those results
across studies. Table III compares the decreasing, fixed-6.2, and reversed
schedules with the same mean expected mutation intensity.

To reproduce the K and R timing comparisons in Section IV-G, filter
`batch_details.csv` in each study by configuration and variant. Compute
`1000 * sum(batch_elapsed_sec) / sum(batch_frames)` for ms/vector.
The summary's elapsed time also includes data preparation.

### Energy and gradient benchmark (Figure 8 and Table V)

```sh
python experiments/benchmark_factorized_explicit.py --output-dir runs/factorized_float32
python experiments/benchmark_factorized_explicit.py --nts 4 --orders 16 64 256 --trials 2 --repeats 3 --float64 --output-dir runs/factorized_float64
```

### Redraw the quantitative figures

```sh
python -m pip install "matplotlib>=3.8"
python tools/plot_paper_results.py --output-dir runs/figures
```

This command reads the archived CSVs under `paper_results/` independently
of any experiments in `runs/`. It generates Figures 3–8 in manuscript panel
order and an extra 16×16 sensitivity plot. Figure 8 is saved as
`fig08_energy_gradient.png`. Styling may differ from the typeset figures.
Zero-BER observations appear as gaps on logarithmic axes. See
[the data index](paper_results/README.md) for the figure and table mapping.
