"""Rebuild Figure 4 from the 8B and 1.7B reruns and earlier vector paths."""
import csv
from pathlib import Path
import hashlib
import math
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
METHODS = {
    "fkl": (r"STEPS (FKL on $\mathcal{K}_y$)", "#1B6F86"),
    "rkl": (r"STEPS (RKL on $\mathcal{E}_y$)", "#7D3C98"),
    "grpo": ("GRPO", "#8E8E8E"),
    "rlsd": ("RLSD", "#5AA05A"),
}
BASELINES = {
    "sdpo": ("SDPO", "#D1493F"),
    "srpo": ("SRPO", "#F28E2B"),
}
RETENTION = 0.85
HASHES = {
    "reward_8b": "3c3c327cabfa819db418a45a3a1187d5eca6e48587cb42791b5bfe1e9016f0eb",
    "validation_8b": "57234e5a1259cd4634c3ad959daa2074af8d00dad219a9264aeda3ed8489ec72",
    "rerun_validation_8b": "05bf9472d726f5c44e835dc671320e3d7c09013c170b77672677718f982286f2",
    "rerun_reward_8b": "ef26771fafd4480af76427d3285f5c638b11b13c83147d33e152eb85a7e72046",
    "digitized": "4fc38342c1fe70915abac818cec2e9a4a5b5b7f0d325ca8e43cebe89d00cf796",
    "validation": "4b4745a38ab1045032fcfd9af5f5fe5864708c871fd5984f9523c2a884c28811",
    "reward": "f33813055b1c9b3e17a202758dbb588ba82434b59fcf518b927691e002bcd1d6",
}

def load(metric, stride, *, large=False):
    if large:
        name = {"validation": "validation8.csv", "reward": "reward.csv"}[metric]
        # Only online-self FKL and GRPO have new 8B traces through step 250.
        keys = {"fkl": "self", "grpo": "grpo"}
        stop = 250
        digest = HASHES[f"rerun_{metric}_8b"]
    else:
        name = f"math-curves-history-0.85-{metric}.csv"
        keys = {key: key for key in METHODS}
        stop = 300
        digest = HASHES[metric]
    src = ROOT / ("qwen3-8b/data" if large else "qwen3-1.7b/csv") / name
    if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{src.name} does not match the archived input. Check file version and line endings.")
    with src.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    steps = [int(row["step"]) for row in rows]
    if steps != list(range(stride, stop + 1, stride)):
        raise ValueError(f"Missing, duplicate, or unexpected {metric} steps")
    curves = {}
    for method, column in keys.items():
        raw = [float(row[f"{column}_raw"]) for row in rows]
        if not all(0 <= v <= 1 for v in raw):
            raise ValueError(f"Invalid {method} {metric} observation")
        denominator = 2048 if metric == "validation" else 256
        if any(abs(x * denominator - round(x * denominator)) > 1e-8 for x in raw):
            raise ValueError(f"Unexpected score granularity for {method} {metric}")
        ema = [raw[0]]
        for v in raw[1:]:
            ema.append(RETENTION * ema[-1] + (1 - RETENTION) * v)
        for step, v, row in zip(steps, ema, rows):
            if not math.isclose(v, float(row[f"{column}_ema"]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"EMA mismatch for {metric} {method} at step {step}")
        curves[method] = (raw, ema)
    return steps, curves

def digitized_baselines():
    src = ROOT / "qwen3-1.7b/plotting/reference/digitized_sdpo_srpo.csv"
    if hashlib.sha256(src.read_bytes()).hexdigest() != HASHES["digitized"]:
        raise ValueError("Unexpected digitized baseline file")
    with src.open(encoding="utf-8", newline="") as handle:
        data = list(csv.DictReader(handle))
    traces = {}
    for metric, stride, last in (("validation", 5, 285), ("reward", 1, 288)):
        for method in BASELINES:
            rows = [r for r in data if r["method"] == method and r["metric"] == metric]
            steps = [int(r["step"]) for r in rows]
            stop = 300 if method == "sdpo" else last
            if steps != list(range(stride, stop + 1, stride)):
                raise ValueError("Unexpected steps in the digitized paths")
            raw = [float(r["digitized_unsmoothed"]) for r in rows]
            smooth = [float(r["digitized_ema"]) for r in rows]
            # Check original EMA within PDF coordinate precision. Plot the
            # digitized paths directly, with no rounding to counts or padding.
            avg = raw[0]
            for v, displayed in zip(raw, smooth):
                avg = RETENTION * avg + (1 - RETENTION) * v
                if abs(avg - displayed) > 5e-5:
                    raise ValueError(f"Check digitized EMA for {metric} {method}")
            traces[metric, method] = (steps, raw, smooth)
    return traces

def digitized_8b(metric):
    """Preserve the selected paths from both earlier 8B panels."""
    if metric == 'validation':
        ranges = {"rkl": (5, 145), "rlsd": (5, 200),
                  "sdpo": (5, 300), "srpo": (5, 300)}
        stride, count, panel = 5, 189, 'a'
    elif metric == 'reward':
        ranges = {"rlsd": (1, 300), "sdpo": (1, 300), "srpo": (1, 300)}
        stride, count, panel = 1, 900, 'b'
    else:
        raise ValueError("Unknown metric")
    src = ROOT / "qwen3-8b/data/historical" / f"digitized_8b_{metric}.csv"
    if hashlib.sha256(src.read_bytes()).hexdigest() != HASHES[f"{metric}_8b"]:
        raise ValueError("Unexpected 8B vector coordinates")
    with src.open(encoding="utf-8", newline="") as handle:
        data = list(csv.DictReader(handle))
    if len(data) != count or {r["method"] for r in data} != set(ranges):
        raise ValueError(f"Unexpected methods or point count in 8B {metric}")
    if any(r['source'] != f"earlier_figure_4{panel}_unverified" for r in data):
        raise ValueError("8B source label mismatch")
    traces = {}
    for method, (first, last) in ranges.items():
        rows = [r for r in data if r["method"] == method]
        steps = [int(r["step"]) for r in rows]
        if steps != list(range(first, last + 1, stride)):
            raise ValueError(f"Unexpected 8B {metric} range for {method}")
        raw = [float(r["digitized_unsmoothed"]) for r in rows]
        smooth = [float(r["digitized_ema"]) for r in rows]
        avg = raw[0]
        for v, displayed in zip(raw, smooth):
            avg = RETENTION * avg + (1 - RETENTION) * v
            if abs(avg - displayed) > 5e-5:
                raise ValueError(f"Check 8B vector paths for {method}")
        traces[method] = (steps, raw, smooth)
    return traces


def main():
    val, rew = load("validation", 5), load("reward", 1)
    reruns = {metric: load(metric, stride, large=True)
              for metric, stride in (("validation", 5), ("reward", 1))}
    original = digitized_baselines()
    historical = {m: digitized_8b(m) for m in ("validation", "reward")}
    for metric, (_, data) in reruns.items():
        if data.keys() & historical[metric].keys():
            raise ValueError(f"Overlapping sources for {metric}")
    checks, v8 = reruns["validation"]
    a, b = v8["fkl"][0], v8["grpo"][0]
    print(f"8B online-self and GRPO at step 250: {a[-1]:.6%}, {b[-1]:.6%}")
    print(f"Online-self higher at {sum(x > y for x,y in zip(a,b))}/{len(checks)} raw checks.")
    for key, (scores, _) in v8.items():
        print(f"8B {key} peak {max(scores):.6%} at "
              f"{[s for s, v in zip(checks, scores) if v == max(scores)]}")
    print("First check above GRPO peak:", next((s for s,y in zip(checks,a) if y>max(b)), None))
    styles = {**METHODS, **BASELINES}
    steps, curves = val
    post = [i for i, s in enumerate(steps) if s > 40]
    for m in METHODS:
        print(f"{m}  step 300 validation = {curves[m][0][-1]:.10f}")
    for m in ("fkl", "rkl"):
        for b in ("grpo", "rlsd"):
            diffs = [curves[m][0][i] - curves[b][0][i] for i in post]
            print(f"{m} vs {b} after step 40  {sum(x > 0 for x in diffs)}/{len(post)} higher, minimum difference {min(diffs):.10f}")
    # Use a shared step axis across the four panels.
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
        "axes.labelweight": "bold", "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .9375,
        "axes.edgecolor": "#111111", "xtick.labelsize": 8.25, "ytick.labelsize": 8.25,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .75,
        "ytick.major.width": .75, "path.simplify": False, "lines.scale_dashes": False,
    })
    width, height = 675, 342
    fig = plt.figure(figsize=(width / 72, height / 72))
    for left, base, metric, title, label, limits, ticks in (
        (54, 156, "validation", "(a) Qwen3-8B validation", "Mean@16", (.18, .73), [.2, .3, .4, .5, .6, .7]),
        (375.75, 156, "reward", "(b) Qwen3-8B reward", "Reward", (.015, .90), [.2, .4, .6, .8]),
        (54, 306, "validation", "(c) Qwen3-1.7B validation", "Mean@16", (.18, .73), [.2, .3, .4, .5, .6, .7]),
        (375.75, 306, "reward", "(d) Qwen3-1.7B reward", "Reward", (.015, .90), [.2, .4, .6, .8]),
    ):
        upper = base == 156
        ax = fig.add_axes([left / width, (height - base) / height, 273.75 / width, 101 / height])
        ax.set_title(title, loc="left", pad=9, color="#151515")
        ax.set_title("Reruns: FKL (self), GRPO" if upper else "Reruns: FKL, RKL, GRPO, RLSD",
                     loc="right", pad=9, fontsize=8.3, fontweight="normal", color="#3D515C")
        ax.set(xlim=(0, 300), ylim=limits, xticks=range(0, 301, 50), yticks=ticks, ylabel=label)
        ax.set_axisbelow(True)
        ax.grid(color="#D6D6D6", linewidth=.525)
        if not upper:
            ax.set_xlabel("Training step")
        ax.axvline(40, color="#525252", lw=.75, ls=(0, (3, 2)), zorder=1)
        for m, (_, color) in styles.items():
            if upper and m in reruns[metric][1]:
                x, data = reruns[metric]
                raw, ema = data[m]
            elif upper:
                if m not in historical[metric]:
                    continue
                x, raw, ema = historical[metric][m]
            elif m in BASELINES:
                x, raw, ema = original[metric, m]
            else:
                steps, series = val if metric == "validation" else rew
                x = steps
                raw, ema = series[m]
            if min(raw) < limits[0] or max(raw) > limits[1]:
                raise ValueError("A data point falls outside the plot")
            ax.plot(x, raw, color=color, lw=.60, alpha=.18 if m in ("fkl", "rkl") else .13, zorder=2)
            ax.plot(x, ema, color=color, lw=2.025 if m in ("fkl", "rkl") else 1.65,
                    alpha=.98, solid_capstyle="round", zorder=3)
    handles = [Line2D([], [], lw=1.7625 if m in ("fkl", "rkl") else 1.5, color=c,
                      label=label, solid_capstyle="round") for m, (label, c) in styles.items()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1-15.25/height), frameon=False,
               ncol=6, handlelength=2.23, handletextpad=.68, columnspacing=2.15,
               prop={"size":8.4, "weight":"bold"}, labelcolor="#151515")
    mark = Line2D([], [], lw=.75, color="#525252", ls=(0, (3, 2)), label="Step 40: distillation ends in the STEPS reruns")
    fig.legend(handles=[mark], loc="center", bbox_to_anchor=(.5, 1-27.9/height),
               handlelength=1.9, handletextpad=.6, fontsize=8.5, frameon=False, labelcolor="#333333")
    fig.savefig(ROOT / "figure4_training_dynamics.pdf",
                metadata={"Title": "Qwen3 training dynamics at 8B and 1.7B", "CreationDate": None, "ModDate": None})
    plt.close(fig)

if __name__ == "__main__":
    main()
