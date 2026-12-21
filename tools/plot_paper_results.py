"""Render the paper's quantitative plots from the archived aggregate CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA = Path(__file__).resolve().parents[1] / "paper_results"
DETECTOR_LABELS = {
    "proposed": "QIMR",
    "proposed_expected_flips_8_4_2": "QIMR",
    "zf": "ZF",
    "lmmse": "LMMSE",
    "mmse_sic": "MMSE-SIC",
    "amp": "AMP",
    "pure_lqa_budgetmatched": "Standalone LQA",
}
ROBUSTNESS_CONFIGS = (
    "64qam_16x16_25dB", "64qam_32x32_30dB",
    "256qam_16x16_35dB", "256qam_32x32_35dB",
)
SENSITIVITY_STUDIES = (
    ("fig09_k", "References K", [1, 2, 3, 5, 8], None),
    ("fig10_r", "Retained parents R", [1, 2, 4, 8], None),
    ("fig11_schedule", "Generation allocation", [0, 1, 2], ["A 1:1:1", "B 3:2:1", "C 6:3:1"]),
)


def read_csv(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_ber(ax, points, label):
    x, y = zip(*sorted(points))
    # A logarithmic axis cannot display a measured BER of zero. Draw a gap
    # at that point and retain the exact measurement in the input CSV.
    ax.plot(x, [value if value > 0 else float("nan") for value in y],
            marker="o", markersize=3, label=label)


def style_ber(ax, title, xlabel):
    ax.set(title=title, xlabel=xlabel, ylabel="BER", yscale="log")
    ax.grid(alpha=0.25, which="both")


def detectors(ax, rows, x_value):
    # Use a stable algorithm/color order within each figure.
    for key, label in DETECTOR_LABELS.items():
        points = [(x_value(row), float(row["ber"])) for row in rows if row["algorithm"] == key]
        if points:
            draw_ber(ax, points, label)


def save(fig, output, filename, legend=True):
    if legend:
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=min(6, len(labels)))
    fig.savefig(output / (filename + ".png"), dpi=220)
    plt.close(fig)


def rayleigh(output):
    rows = read_csv("rayleigh_ber.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for row_index, size in enumerate((16, 32)):
        for column, order in enumerate((16, 64, 256)):
            ax = axes[row_index, column]
            letter = chr(ord("a") + row_index * axes.shape[1] + column)
            panel = [row for row in rows if int(row["M"]) == order and int(row["Nt"]) == size]
            detectors(ax, panel, lambda row: float(row["snr_db"]))
            style_ber(ax, f"({letter}) {size}×{size} {order}-QAM", "SNR (dB)")
    save(fig, output, "fig03_rayleigh")


def correlation(output):
    rows = read_csv("spatial_correlation.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), layout="constrained")
    for letter, ax, config in zip("abcd", axes.flat, ROBUSTNESS_CONFIGS):
        panel = [row for row in rows if row["config"] == config]
        detectors(ax, panel, lambda row: float(row["rho"]))
        ax.set_xticks([0, 0.1, 0.3, 0.5, 0.7])
        style_ber(ax, f"({letter}) {config_label(config)}", "Correlation coefficient")
    save(fig, output, "fig04_spatial_correlation")


def config_label(config):
    order, size, snr = config.split("_")
    return f"{size.replace('x', '×')} {order.replace('qam', '-QAM')}, {snr[:-2]} dB"


def csi(output):
    rows = read_csv("csi_error.csv")
    levels = ("perfect", "-30", "-20", "-10")
    fig, axes = plt.subplots(3, 4, figsize=(13, 8), layout="constrained")
    for index, config in enumerate(ROBUSTNESS_CONFIGS):
        for row_index, rho in enumerate((0, 0.3, 0.7)):
            ax = axes[row_index, index]
            panel = [row for row in rows if row["config"] == config and float(row["rho"]) == rho]
            detectors(ax, panel, lambda row: levels.index(row["nmse_db"]))
            ax.set_xticks(range(len(levels)), ["Perfect", "−30", "−20", "−10"])
            style_ber(ax, f"{config_label(config)}\nρ = {rho:g}", "CSI NMSE (dB)")
    save(fig, output, "fig05_csi_error")


def umi(output):
    rows = read_csv("umi.csv")
    cases = (("mu_umi_nlos", "Forced NLOS"), ("mu_umi_mixed", "Mixed LOS/NLOS"))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5), layout="constrained")
    for row_index, (case, name) in enumerate(cases):
        for column, (order, size) in enumerate(((64, 16), (256, 16), (64, 32), (256, 32))):
            ax = axes[row_index, column]
            letter = chr(ord("a") + row_index * axes.shape[1] + column)
            panel = [row for row in rows if row["channel_case"] == case
                     and int(row["M"]) == order and int(row["Nt"]) == size]
            detectors(ax, panel, lambda row: float(row["snr_db"]))
            style_ber(ax, f"({letter}) {name}\n{size}×{size} {order}-QAM", "SNR (dB)")
    save(fig, output, "fig06_umi")


def sensitivity(output):
    rows = read_csv("sensitivity.csv")
    for size, filename in ((32, "fig07_sensitivity"), (16, "extra_sensitivity_16x16")):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
        for letter, ax, (study, xlabel, ticks, labels) in zip("abc", axes, SENSITIVITY_STUDIES):
            panel = [row for row in rows if row["figure"] == study and f"_{size}x{size}_" in row["config"]]
            for config in dict.fromkeys(row["config"] for row in panel):
                points = [(int(row["x"]), float(row["ber"])) for row in panel if row["config"] == config]
                draw_ber(ax, points, config_label(config).split(" ", 1)[1])
            ax.set_xticks(ticks, labels)
            style_ber(ax, f"({letter}) {size}×{size}", xlabel)
        save(fig, output, filename)


def efficiency(output):
    rows = read_csv("factorized_float32.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    for letter, ax, order in zip("abc", axes, (16, 64, 256)):
        panel = sorted((row for row in rows if int(row["M"]) == order),
                       key=lambda row: int(row["Nt"]))
        sizes = [int(row["Nt"]) for row in panel]
        for column, label in (("factorized_sec", "Prefix chain"), ("explicit_sec", "Explicit polynomial")):
            ax.plot(sizes, [1000 * float(row[column]) for row in panel], marker="o" if column == "factorized_sec" else "s",
                    linestyle="-" if column == "factorized_sec" else "--", label=label)
        ax.set(title=f"({letter}) {order}-QAM", xlabel="Transmit antennas", ylabel="Time (ms)", yscale="log")
        ax.set_xticks(sizes)
        ax.grid(alpha=0.25, which="both")
    save(fig, output, "fig08_energy_gradient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for render in (rayleigh, correlation, csi, umi, sensitivity, efficiency):
        render(args.output_dir)
    print(f"Figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
