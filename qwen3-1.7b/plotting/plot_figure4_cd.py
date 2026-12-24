"""Plot the Qwen3-1.7B reruns in STEPS Figure 4(c,d) using the bundle's CSV files."""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RERUNS = ("fkl", "rkl", "grpo", "rlsd")
HISTORY = ("sdpo", "srpo")
STYLE = {
    "fkl": (r"STEPS (FKL on $\mathcal{K}_y$)", "#1B6F86"),
    "rkl": (r"STEPS (RKL on $\mathcal{E}_y$)", "#7D3C98"),
    "grpo": ("GRPO", "#8E8E8E"),
    "rlsd": ("RLSD", "#5AA05A"),
    "sdpo": ("SDPO", "#D1493F"),
    "srpo": ("SRPO", "#F28E2B"),
}
METRICS = {
    "validation": ("Mean@16", 5, 2048, "val-core/openthoughts_math/acc/mean@16"),
    "reward": ("Reward", 1, 256, "critic/rewards/mean"),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_series(rows, metric, method, historical=False):
    """Validate all timestamps and both paths before plotting the exported values."""
    _, stride, denominator, _ = METRICS[metric]
    end = 300
    if method == "srpo":
        end = 285 if metric == "validation" else 288
    steps = [int(row["step"]) for row in rows]
    if steps != list(range(stride, end + 1, stride)):
        raise ValueError(f"{method} {metric}: missing, duplicate or out-of-order steps")
    raw_key, ema_key = ("digitized_unsmoothed", "digitized_ema") if historical else (
        f"{method}_raw", f"{method}_ema")
    raw = [float(row[raw_key]) for row in rows]
    ema = [float(row[ema_key]) for row in rows]
    # The older baselines come from rounded vector coordinates.
    tol = 5e-5 if historical else 1e-12
    expected = raw[0]
    for step, y, avg in zip(steps, raw, ema):
        if not (0 <= y <= 1 and 0 <= avg <= 1):
            raise ValueError(f"{method} {metric}: invalid value at step {step}")
        if not historical and abs(y * denominator - round(y * denominator)) > 1e-8:
            raise ValueError(f"{method} {metric}: inconsistent denominator at step {step}")
        expected = 0.85 * expected + 0.15 * y
        if not math.isclose(expected, avg, rel_tol=0, abs_tol=tol):
            raise ValueError(f"{method} {metric}: EMA mismatch at step {step}")
    return steps, raw, ema


def load_curves(include_history):
    curves = {}
    for metric in METRICS:
        rows = read_csv(ROOT / "csv" / f"math-curves-history-0.85-{metric}.csv")
        for method in RERUNS:
            curves[metric, method] = read_series(rows, metric, method)
    if include_history:
        historical = read_csv(HERE / "reference" / "digitized_sdpo_srpo.csv")
        for metric in METRICS:
            for method in HISTORY:
                rows = [r for r in historical if r["metric"] == metric and r["method"] == method]
                curves[metric, method] = read_series(rows, metric, method, historical=True)
    return curves


def check_logs(curves):
    """Compare each available JSONL series by global step, with no interpolation."""
    for method in RERUNS:
        path = ROOT / "logs" / method / "metrics.jsonl"
        if not path.is_file():
            print(f"{method}: CSV only, no metrics.jsonl to compare")
            continue
        observed = {metric: {} for metric in METRICS}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                step, data = int(record["step"]), record["data"]
                for metric, (_, _, _, field) in METRICS.items():
                    if field in data:
                        if step in observed[metric]:
                            raise ValueError(f"{method} {metric}: duplicate metric at step {step}")
                        observed[metric][step] = float(data[field])
        for metric, values in observed.items():
            steps, raw, _ = curves[metric, method]
            if sorted(values) != steps:
                raise ValueError(f"{method} {metric}: CSV and JSONL steps differ")
            for step, y in zip(steps, raw):
                if not math.isclose(values[step], y, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"{method} {metric}: CSV and JSONL differ at step {step}")
            print(f"{method} {metric}: {len(steps)} values match metrics.jsonl")


def draw(curves, out, include_history):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcdefaults()
    mpl.rcParams.update({
        "pdf.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
        "axes.labelweight": "bold", "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .9375,
        "axes.edgecolor": "#111111", "xtick.labelsize": 8.25, "ytick.labelsize": 8.25,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .75,
        "ytick.major.width": .75, "path.simplify": False, "lines.scale_dashes": False,
    })
    methods = RERUNS + HISTORY if include_history else RERUNS
    # Same axis sizes, limits, marker and line styles as the manuscript's lower row.
    width, height = 675, 208
    fig = plt.figure(figsize=(width / 72, height / 72))
    for left, metric, title, limits, ticks in (
        (54, "validation", "(c) Qwen3-1.7B validation", (.18, .73), [.2, .3, .4, .5, .6, .7]),
        (375.75, "reward", "(d) Qwen3-1.7B reward", (.015, .90), [.2, .4, .6, .8]),
    ):
        ax = fig.add_axes([left / width, 36 / height, 273.75 / width, 101 / height])
        ax.set_title(title, loc="left", pad=9, color="#151515")
        if include_history:
            ax.set_title("Reruns: FKL, RKL, GRPO, RLSD", loc="right", pad=9,
                         fontsize=8.3, fontweight="normal", color="#3D515C")
        ax.set(xlim=(0, 300), ylim=limits, xticks=range(0, 301, 50), yticks=ticks,
               xlabel="Training step", ylabel=METRICS[metric][0])
        ax.set_axisbelow(True)
        ax.grid(color="#D6D6D6", lw=.525)
        ax.axvline(40, color="#525252", lw=.75, ls=(0, (3, 2)), zorder=1)
        for method in methods:
            x, raw, ema = curves[metric, method]
            if min(raw) < limits[0] or max(raw) > limits[1]:
                raise ValueError(f"{method} {metric}: data outside the paper's axes")
            color = STYLE[method][1]
            steps = method in ("fkl", "rkl")
            ax.plot(x, raw, color=color, lw=.6, alpha=.18 if steps else .13, zorder=2)
            ax.plot(x, ema, color=color, lw=2.025 if steps else 1.65,
                    alpha=.98, zorder=3, solid_capstyle="round")
    handles = [Line2D([], [], color=STYLE[m][1], label=STYLE[m][0],
                      lw=1.7625 if m in ("fkl", "rkl") else 1.5) for m in methods]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1 - 14 / height),
               frameon=False, ncol=len(methods), handlelength=2.23, handletextpad=.68,
               columnspacing=2.15, prop={"size": 8.4, "weight": "bold"}, labelcolor="#151515")
    label = "STEPS distillation ends at step 40 (dashed line)"
    if include_history:
        label += "    |    SDPO and SRPO use digitized curves (1,000 validation problems)"
    else:
        label += "    |    Four reruns on the same 128 validation problems"
    fig.text(.5, 1 - 32 / height, label, ha="center", va="center", fontsize=8.4, color="#373737")
    out.mkdir(parents=True, exist_ok=True)
    stem = out / ("figure4_cd" if include_history else "figure4_cd_reruns")
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=192)
    plt.close(fig)
    print(f"Wrote {stem.name}.pdf and {stem.name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures", help="Output directory")
    parser.add_argument("--reruns-only", action="store_true", help="Use only the two CSV exports")
    parser.add_argument("--check-logs", action="store_true", help="Verify any available metrics.jsonl")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without plotting")
    args = parser.parse_args()
    curves = load_curves(not args.reruns_only)
    print("Checked steps, scores and EMA for 60 validation checks and 300 rewards per rerun.")
    if args.check_logs:
        check_logs(curves)
    if not args.check_only:
        draw(curves, args.out, False)
        if not args.reruns_only:
            draw(curves, args.out, True)


if __name__ == "__main__":
    main()
