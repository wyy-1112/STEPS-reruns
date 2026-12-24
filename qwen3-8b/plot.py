"""Validate the 8B exports and reproduce Figures 1, 4(a,b) and 8."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent


def read_csv(filename):
    with (ROOT / "data" / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_files(reruns_only):
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        checksum, filename = entry.split(maxsplit=1)
        if reruns_only and filename.startswith("data/historical/"):
            continue
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Changed input file: {filename}")


def load_export(name, stride, stop, methods, denominator=None):
    """Return each method’s recorded steps, raw observations and checked EMA."""
    data = read_csv(name)
    steps = [int(row["step"]) for row in data]
    if steps != list(range(stride, stop + 1, stride)):
        raise ValueError(f"Unexpected training steps in {name}")
    curves = {}
    for method in methods:
        raw = [float(row[f"{method}_raw"]) for row in data]
        ema = [float(row[f"{method}_ema"]) for row in data]
        expected = board = raw[0]
        for i, (step, x, y) in enumerate(zip(steps, raw, ema)):
            if not math.isfinite(x) or x < 0 or (denominator and x > 1):
                raise ValueError(f"Invalid {method} observation at step {step} in {name}")
            if denominator and not (x * denominator).is_integer():
                raise ValueError(f"Unexpected {method} score grid at step {step} in {name}")
            if i:
                expected = .85 * expected + .15 * x
                board = .80 * board + .20 * x
            if not math.isclose(y, expected, rel_tol=0, abs_tol=5e-12):
                raise ValueError(f"EMA mismatch at step {step} in {name}")
            if stride == 1:
                other = float(data[i][f"{method}_ema_board"])
                if not math.isclose(other, board, rel_tol=0, abs_tol=5e-12):
                    raise ValueError(f"Board EMA mismatch at step {step} in {name}")
        curves[method] = (steps, raw, ema)
    return curves


def load_runs():
    pair = ("grpo", "self")
    runs = {
        "validation": load_export("validation8.csv", 5, 250, pair, 2048),
        "early": load_export("validation.csv", 5, 150, pair + ("ann32b",), 2048),
        "reward": load_export("reward.csv", 1, 250, pair, 256),
        "entropy": load_export("entropy.csv", 1, 250, pair),
        "length": load_export("length.csv", 1, 250, pair),
    }
    for key in pair:
        for full, short in zip(runs["validation"][key], runs["early"][key]):
            if full[:len(short)] != short:
                raise ValueError(f"Validation exports disagree for {key}")
    steps, online, _ = runs["validation"]["self"]
    baseline = runs["validation"]["grpo"][1]
    wins = sum(x > y for x, y in zip(online, baseline))
    ties = sum(x == y for x, y in zip(online, baseline))
    print(f"Raw validation checks for online-self vs GRPO: {wins} higher, "
          f"{ties} equal, {len(steps) - ties - wins} lower.")
    for key, (checks, scores, _) in runs["validation"].items():
        peak = max(scores)
        best = [step for step, score in zip(checks, scores) if score == peak]
        print(f"{key} peak {peak:.2%} at {best}, step {checks[-1]} {scores[-1]:.2%}.")
    first = next(((t, v) for t, v in zip(steps, online) if v > max(baseline)), None)
    if first:
        print(f"Online-self first exceeded GRPO's peak at step {first[0]} ({first[1]:.2%}).")
    post = [x for t, x in zip(steps, online) if t >= 40]
    print(f"Online-self from step 40 through {steps[-1]}: "
          f"{min(post):.2%} to {max(post):.2%} over {len(post)} checks.")
    return runs


DIAGNOSTICS = {
    "self": ("STEPS (FKL, online-self)", "#2563EB", "-"),
    "grpo": ("GRPO", "#6F798C", (0, (4.6, 3.1))),
    "sdpo": ("SDPO", "#D95567", "-"),
    "srpo": ("SRPO", "#C58B2A", "-"),
}
# Panel positions and units follow the original 756 by 255.6 point artwork.
PANELS = {
    "entropy": (53.676, "(a) Actor entropy", "Nats", (0, 1.95), [0, .5, 1, 1.5]),
    "validation": (304.512658, "(b) Validation accuracy", "Mean@16 (%)", (30, 72), [30, 40, 50, 60, 70]),
    "length": (555.349315, "(c) Response length", "Tokens (k)", (0, 5.2), [0, 1, 2, 3, 4, 5]),
}


@mpl.rc_context()
def figure1(runs, output, reruns_only):
    historical = [] if reruns_only else read_csv("historical/digitized_sdpo_srpo.csv")
    methods = {k: v for k, v in DIAGNOSTICS.items() if historical or k in runs["entropy"]}
    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "path.simplify": False, "lines.solid_capstyle": "round",
                         "lines.dash_capstyle": "round", "axes.linewidth": .65})
    fig = plt.figure(figsize=(10.5, 3.55))
    ink = "#333B4B"
    for metric, (left, title, label, bounds, ticks) in PANELS.items():
        scale = {"entropy": 1, "validation": 100, "length": .001}[metric]
        curves = {m: (steps, [v * scale for v in avg])
                  for m, (steps, _, avg) in runs[metric].items()}
        for method in ("sdpo", "srpo") if historical else ():
            rows = [r for r in historical if r["metric"] == metric and r["method"] == method]
            xs = [float(r["step_coordinate"]) for r in rows]
            ys = [float(r["plot_value"]) for r in rows]
            if any(a >= b for a, b in zip(xs, xs[1:])) or abs(xs[-1] - 300) > .005:
                raise ValueError(f"Unexpected historical path for {method} {metric}")
            curves[method] = xs, ys
        ax = fig.add_axes([left / 756, .185, 189.310685 / 756, .59])
        ax.set(xlim=(0, 300), ylim=bounds, xticks=[0, 100, 200, 300], facecolor="#FCFDFE")
        ax.set_yticks(ticks, labels=[f"{x:g}" for x in ticks])
        ax.set_ylabel(label, fontsize=10.8, labelpad=7)
        ax.tick_params(width=.65, length=2.8, pad=4.2, labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E9EDF2", linewidth=.52)
        ax.set_title(title, loc="left", color=ink, fontsize=12.2, weight="bold", pad=18.4)
        ax.axvspan(0, 40, color="#DCEBEA", alpha=.34, zorder=0)
        ax.axvline(40, color="#ADC7C8", lw=.78, ls=(0, (2, 3.1)), zorder=1.6)
        for method in ("grpo", "sdpo", "srpo", "self"):
            if method not in methods:
                continue
            _, color, style = methods[method]
            xs, ys = curves[method]
            if min(xs) < 0 or max(xs) > 300 or not all(bounds[0] <= y <= bounds[1] for y in ys):
                raise ValueError(f"Path outside the axes: {method} {metric}")
            ax.plot(xs, ys, color=color, lw=1.72 if method == "self" else 1.32,
                    ls=style, zorder=4 if method == "self" else 3)
            if metric == "length":
                ax.plot(xs[-1], ys[-1], "o", ms=2.65, mfc="white", mec=color, mew=.78,
                        clip_on=False, zorder=5)
        if metric == "entropy":
            ax.annotate("STEPS guidance", xy=(22, 1.37), xytext=(89, 1.68),
                        color="#C62828", fontsize=9.6,
                        arrowprops=dict(arrowstyle="->", color="#7BA2A5", lw=1,
                                        connectionstyle="arc3,rad=.35", relpos=(0,.5), shrinkA=4, shrinkB=0))
    handles = [Line2D([], [], color=color, label=name, ls=style, lw=1.85 if key == "self" else 1.4)
               for key, (name, color, style) in methods.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.528, .9785),
               frameon=False, ncol=len(methods), handlelength=2.2, handletextpad=.65, borderaxespad=0,
               borderpad=.1, columnspacing=1.75, fontsize=10.4, labelcolor=ink)
    fig.text(.528, .0691, "Training step", fontsize=11, ha="center")
    fig.savefig(output / "figure1_diagnostics.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


DYNAMICS = {
    "self": (r"STEPS (FKL on $\mathcal{K}_y$)", "#1B6F86"),
    "rkl": (r"STEPS (RKL on $\mathcal{E}_y$)", "#7D3C98"),
    "grpo": ("GRPO", "#8E8E8E"),
    "rlsd": ("RLSD", "#5AA05A"),
    "sdpo": ("SDPO", "#D1493F"),
    "srpo": ("SRPO", "#F28E2B"),
}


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
    data = read_csv(f"historical/digitized_8b_{metric}.csv")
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
            avg = .85 * avg + .15 * v
            if not (0 <= v <= 1 and abs(avg - displayed) <= 5e-5):
                raise ValueError(f"Check 8B vector paths for {method}")
        traces[method] = (steps, raw, smooth)
    return traces


@mpl.rc_context()
def figure4(runs, output, reruns_only):
    styles = {k: v for k, v in DYNAMICS.items() if not reruns_only or k in runs["validation"]}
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
    width, height = 675, 192
    fig = plt.figure(figsize=(width / 72, height / 72))
    for left, base, metric, title, label, limits, ticks in (
        (54, 156, "validation", "(a) Qwen3-8B validation", "Mean@16", (.18, .73), [.2, .3, .4, .5, .6, .7]),
        (375.75, 156, "reward", "(b) Qwen3-8B reward", "Reward", (.015, .90), [.2, .4, .6, .8]),
    ):
        series = dict(runs[metric])
        if not reruns_only:
            older = digitized_8b(metric)
            if series.keys() & older.keys():
                raise ValueError(f"Overlapping sources for {metric}")
            series.update(older)
        ax = fig.add_axes([left / width, (height - base) / height, 273.75 / width, 101 / height])
        ax.set_title(title, loc="left", pad=9, color="#151515")
        ax.set_title("Reruns: FKL (self), GRPO",
                     loc="right", pad=9, fontsize=8.3, fontweight="normal", color="#3D515C")
        ax.set(xlim=(0, 300), ylim=limits, xticks=range(0, 301, 50), yticks=ticks, ylabel=label)
        ax.set_axisbelow(True)
        ax.grid(color="#D6D6D6", linewidth=.525)
        ax.set_xlabel("Training step")
        ax.axvline(40, color="#525252", lw=.75, ls=(0, (3, 2)), zorder=1)
        for m, (_, color) in styles.items():
            if m not in series:
                continue
            x, raw, ema = series[m]
            if min(raw) < limits[0] or max(raw) > limits[1]:
                raise ValueError("A data point falls outside the plot")
            ax.plot(x, raw, color=color, lw=.60, alpha=.18 if m in ("self", "rkl") else .13, zorder=2)
            ax.plot(x, ema, color=color, lw=2.025 if m in ("self", "rkl") else 1.65,
                    alpha=.98, solid_capstyle="round", zorder=3)
    handles = [Line2D([], [], lw=1.7625 if m in ("self", "rkl") else 1.5, color=c,
                      label=label, solid_capstyle="round") for m, (label, c) in styles.items()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 1-15.25/height), frameon=False,
               ncol=len(styles), handlelength=2.23, handletextpad=.68, columnspacing=2.15,
               prop={"size":8.4, "weight":"bold"}, labelcolor="#151515")
    mark = Line2D([], [], lw=.75, color="#525252", ls=(0, (3, 2)), label="Step 40: distillation ends in the STEPS reruns")
    fig.legend(handles=[mark], loc="center", bbox_to_anchor=(.5, 1-27.9/height),
               handlelength=1.9, handletextpad=.6, fontsize=8.5, frameon=False, labelcolor="#333333")
    fig.savefig(output / "figure4_8b.pdf",
                metadata={"Title": "Qwen3-8B training dynamics", "CreationDate": None, "ModDate": None})
    plt.close(fig)

EARLY = {
    "grpo": ("GRPO", "#888888", (0, (4.2, 2.0)), 1.50),
    "self": ("STEPS · Online-self", "#1E6B9E", "-", 1.85),
    "ann32b": ("STEPS · Qwen3-32B annotator", "#0F7A7A", "-", 1.85),
}

@mpl.rc_context()
def figure8(runs, output):
    steps = runs["early"]["grpo"][0]
    raw = {k: v[1] for k, v in runs["early"].items()}
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
        "font.sans-serif": ["Arial","Liberation Sans","DejaVu Sans"],
        "axes.labelsize": 10.5, "axes.labelweight": "bold",
        "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": .85, "axes.edgecolor": "#424242",
        "xtick.labelsize": 9.3, "ytick.labelsize": 9.3,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "path.simplify": False, "lines.scale_dashes": False,
    })
    width, height = 576, 177
    fig = plt.figure(figsize=(width/72,height/72))
    for left, span, title, step_min, limits, ticks in [
        (43, 302, "(a) Early validation", 0, (.395,.715), [.4,.5,.6,.7]),
        (388, 175, "(b) Steps 110–150", 110, (.58,.71), [.58,.62,.66,.70]),
    ]:
        ax=fig.add_axes([left/width,32/height,span/width,103/height])
        ax.set_title(title,loc="left",pad=5,color="#222222")
        ax.set(xlim=(step_min,150),ylim=limits,yticks=ticks,
               xticks=[0,20,40,60,80,100,120,150] if not step_min else [110,120,130,140,150],
               xlabel="Training step")
        ax.set_axisbelow(True)
        ax.grid(color="#D9D9D9",lw=.5,ls=(0,(2,2)))
        if not step_min:
            ax.set_ylabel("Mean@16")
            ax.axvspan(0,40,color="#FCF4E3",alpha=.82,zorder=0)
            ax.axvline(40,ls=(0,(3.3,2.3)),lw=.8,color="#B48944",zorder=1)
            ax.text(20,.696,"KL active",ha="center",va="center",fontsize=8.6,color="#805716",
                    bbox=dict(boxstyle="square,pad=.1",facecolor="#FDF6E8",edgecolor="none"))
        for key, (_, color, ls, lw) in EARLY.items():
            pts=[(s,v) for s,v in zip(steps,raw[key]) if s>=step_min]
            x,y=zip(*pts)
            ax.plot(x,y,color=color,ls=ls,lw=lw,solid_capstyle="round",
                    marker="o" if step_min else None,markersize=3.1,
                    markeredgewidth=0,clip_on=False,zorder=3)
    handles=[Line2D([],[],label=lab,color=col,ls=ls,lw=lw) for lab,col,ls,lw in EARLY.values()]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.51,.937),ncol=3,
               frameon=False,handlelength=2.5,handletextpad=.58,columnspacing=2.8,fontsize=10.2)
    fig.savefig(output / "figure8_early_validation.pdf",
                metadata={"Title":"Early Qwen3-8B validation with 32B and online self-annotation",
                          "CreationDate":None,"ModDate":None})
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reruns-only", action="store_true",
                        help="Exclude digitized historical curves in Figures 1 and 4.")
    parser.add_argument("--output", type=Path, help="Directory for the three PDFs.")
    args = parser.parse_args()
    output = args.output or ROOT / ("reruns" if args.reruns_only else "figures")
    verify_files(args.reruns_only)
    runs = load_runs()
    output.mkdir(exist_ok=True, parents=True)
    figure1(runs, output, args.reruns_only)
    figure4(runs, output, args.reruns_only)
    figure8(runs, output)
    print(f"Figures saved in {output}")


if __name__ == "__main__":
    main()
