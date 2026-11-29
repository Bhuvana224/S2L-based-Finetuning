"""
Plots for the sequential-finetuning experiments (for the research presentation).

Input: a consolidated results .json file (see random_results_0.02.json), or a folder containing run
folders (or a single run folder). A run folder is
    <run>/after_<task>/results.json      (R matrix + replay / ratio / seed / order)
    <run>/tasks_log.txt                  (optional; HF Trainer log -> loss curves, runtimes)

Output, one directory per replay/ratio pair so it matches the values in results.json:
    <out>/<replay>_<ratio>_s<seed>/   loss_per_stage, loss_all_stages, eval_by_stage,
                                      results_heatmap, forgetting, training_cost, metrics.csv
    <out>/comparison/                 (only if >= 2 configs) final_scores, avg_score_by_stage,
                                      forgetting_bwt   (seeds of one config -> mean +- std)

Usage:
    python Model_Visualization/visualize.py random_results_0.02.json
    python Model_Visualization/visualize.py random_results_0.02.json bhuvana_results.json   (adds comparison plots)
    python Model_Visualization/visualize.py Random_Subset_Saved_Adapters/adapters
    python Model_Visualization/visualize.py <parent> --out my_plots --smooth 3 --format png,pdf
"""
import argparse
import ast
import csv
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from aggregate_results import metrics  # noqa: E402  (avg final, forgetting, BWT)

# ---- style: validated categorical palette (slots 1-8, light surface), fixed order ----
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TASK_SLOT = {"gsm8k": 0, "wikisql": 1, "xsum": 2, "pubmedqa": 3}  # colour follows the entity
METRIC_NAME = {"gsm8k": "accuracy", "wikisql": "accuracy", "pubmedqa": "accuracy", "xsum": "ROUGE-L F1"}

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "legend.fontsize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "lines.linewidth": 2.2, "lines.markersize": 8,
})

SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#f1f6fd", "#9cc3f0", "#257de0", "#0f3f7a"])


def task_slot(task, order):
    return TASK_SLOT.get(task, (len(TASK_SLOT) + order.index(task)) % len(SERIES))


def tcolor(task, order):
    return SERIES[task_slot(task, order)]


def tmark(task, order):
    return MARKERS[task_slot(task, order)]


# ------------------------------------------------------------------ data loading
@dataclass
class Stage:
    task: str
    n_new: int = 0
    n_replay: int = 0
    steps: list = field(default_factory=list)    # global-in-stage step for each logged point
    epochs: list = field(default_factory=list)
    loss: list = field(default_factory=list)
    runtime_min: float = None
    train_loss: float = None
    total_steps: int = None


@dataclass
class Run:
    path: str
    replay: str
    ratio: float
    seed: int
    order: list
    R: dict
    stages: list  # list[Stage] (may be empty if no log)

    @property
    def config(self):
        return self.replay if self.replay in ("none", "full") else f"{self.replay} {self.ratio:g}"

    @property
    def name(self):
        if self.replay in ("none", "full"):
            return f"{self.replay}_s{self.seed}"
        return f"{self.replay}_{self.ratio:g}_s{self.seed}"

    @property
    def done(self):
        return [t for t in self.order if t in self.R]


STAGE_RE = re.compile(r"=== Stage (\d+)/(\d+): (\w+) \| (\d+) new \+ (\d+) replay rows ===")


def parse_log(text):
    """Return {task: Stage}. A resumed run repeats earlier results; later segments win."""
    stages, cur = {}, None
    for line in text.splitlines():
        line = line.strip()
        m = STAGE_RE.search(line)
        if m:
            cur = Stage(m.group(3), int(m.group(4)), int(m.group(5)))
            stages[cur.task] = cur
            continue
        if cur is None or not line.startswith("{'"):
            continue
        try:
            d = ast.literal_eval(line)
        except (ValueError, SyntaxError):
            continue
        if "loss" in d and "epoch" in d:
            cur.epochs.append(float(d["epoch"]))
            cur.loss.append(float(d["loss"]))
        elif "train_runtime" in d:
            cur.runtime_min = d["train_runtime"] / 60
            cur.train_loss = d.get("train_loss")
            cur.total_steps = round(d["train_runtime"] * d.get("train_steps_per_second", 0)) or None
            cur.max_epoch = d.get("epoch", 2.0)
    for s in stages.values():
        me = getattr(s, "max_epoch", max(s.epochs, default=1.0))
        if s.total_steps:
            s.steps = [e / me * s.total_steps for e in s.epochs]
        else:
            s.steps = [(i + 1) * 20 for i in range(len(s.epochs))]
            s.total_steps = s.steps[-1] if s.steps else 0
    return stages


def find_run_dirs(parent):
    found = []
    for root, dirs, _ in os.walk(parent):
        if any(d.startswith("after_") and os.path.exists(os.path.join(root, d, "results.json")) for d in dirs):
            found.append(root)
            dirs[:] = []
    return sorted(found)


def load_run(run_dir):
    metas = []
    for d in sorted(os.listdir(run_dir)):
        p = os.path.join(run_dir, d, "results.json")
        if d.startswith("after_") and os.path.exists(p):
            with open(p) as f:
                metas.append(json.load(f))
    best = max(metas, key=lambda m: len(m["R"]))  # last completed stage holds the full matrix
    stages = []
    log = os.path.join(run_dir, "tasks_log.txt")
    if os.path.exists(log):
        with open(log, errors="replace") as f:
            parsed = parse_log(f.read())
        stages = [parsed[t] for t in best["order"] if t in parsed]
    return Run(run_dir, best["replay"], best.get("ratio", 0.0), best.get("seed", 0), best["order"], best["R"], stages)


def load_json_run(path):
    """Build a Run from a single consolidated results file (e.g. random_results_0.02.json):
    {order, replay, ratio, seed, epochs, R, stages: {task: {n_new, n_replay, steps, train_time_s, log}}}"""
    with open(path) as f:
        d = json.load(f)
    max_epoch = float(d.get("epochs") or 2.0)
    stages = []
    for t in d["order"]:
        j = (d.get("stages") or {}).get(t)
        if not j:
            continue
        st = Stage(t, j.get("n_new", 0), j.get("n_replay", 0))
        for e in j.get("log", []):
            st.epochs.append(float(e["epoch"]))
            st.loss.append(float(e["loss"]))
        st.total_steps = j.get("steps") or (max(e["step"] for e in j["log"]) if j.get("log") else 0)
        if j.get("train_time_s") is not None:
            st.runtime_min = j["train_time_s"] / 60
        st.train_loss = j.get("final_train_loss")
        st.steps = [e / max_epoch * st.total_steps for e in st.epochs]
        stages.append(st)
    return Run(path, d["replay"], d.get("ratio", 0.0), d.get("seed", 0), d["order"], d["R"], stages)


# ------------------------------------------------------------------ helpers
def save(fig, outdir, name, formats):
    os.makedirs(outdir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return [f"{name}.{e}" for e in formats]


def smooth(y, k):
    if k <= 1 or len(y) < k:
        return np.asarray(y)
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def run_title(run, what):
    return f"{what}\n{run.config} replay, seed {run.seed}" if run.replay not in ("none", "full") else \
        f"{what}\n{run.replay} replay, seed {run.seed}"


def pct(v):
    return f"{v * 100:.0f}"


# ------------------------------------------------------------------ per-run plots
def plot_loss_per_stage(run, sm):
    st = [s for s in run.stages if s.loss]
    if not st:
        return None
    n = len(st)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.5 * cols, 4.2 * rows), squeeze=False)
    for ax, s in zip(axes.flat, st):
        c = tcolor(s.task, run.order)
        ax.plot(s.epochs, s.loss, color=c, alpha=0.3, lw=1.4)
        ax.plot(s.epochs, smooth(s.loss, sm), color=c, lw=2.4)
        ax.set_title(f"{s.task}", loc="left", fontweight="bold")
        ax.text(0.98, 0.95, f"{s.n_new} new + {s.n_replay} replay rows", transform=ax.transAxes,
                ha="right", va="top", fontsize=10, color=MUTED)
        ax.set_xlabel("epoch")
        ax.set_ylabel("training loss")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(run_title(run, "Training loss per stage"), y=1.02, fontsize=16, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_loss_all(run, sm):
    st = [s for s in run.stages if s.loss]
    if not st:
        return None
    fig, ax = plt.subplots(figsize=(11, 4.8))
    off = 0
    for s in st:
        c = tcolor(s.task, run.order)
        x = np.array(s.steps) + off
        ax.axvspan(off, off + s.total_steps, color=c, alpha=0.07, lw=0)
        ax.plot(x, smooth(s.loss, sm), color=c, lw=2.4)
        narrow = s.total_steps < 0.1 * sum(q.total_steps for q in st)
        ax.text(off + s.total_steps if narrow else off + s.total_steps / 2, 1.01, s.task,
                transform=ax.get_xaxis_transform(), ha="right" if narrow else "center", va="bottom", fontsize=12, fontweight="bold", color=TEXT)
        off += s.total_steps
    ax.set_yscale("log")
    ax.set_xlim(0, off)
    ax.set_xlabel("optimizer steps (cumulative)")
    ax.set_ylabel("training loss (log scale)")
    ax.set_title(run_title(run, "Training loss across the task sequence"), loc="left", pad=34, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_eval_by_stage(run):
    rows = ["base"] + run.done
    order = run.order
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ends = []
    for t in order:
        y = [run.R[r][t] for r in rows]
        c, m = tcolor(t, order), tmark(t, order)
        ax.plot(x, y, color=c, marker=m, label=t)
        if t in rows:  # the stage that trains this task: ringed marker
            i = rows.index(t)
            ax.plot(i, y[i], marker=m, ms=15, mfc="none", mec=c, mew=2)
        ends.append((y[-1], t))
    # direct end-labels, nudged apart
    ends.sort()
    last_y = -9
    for v, t in ends:
        ypos = max(v, last_y + 0.055)
        last_y = ypos
        ax.annotate(t, (x[-1], v), (x[-1] + 0.12, ypos), va="center", fontsize=11, color=TEXT,
                    annotation_clip=False)
    ax.set_xticks(x)
    ax.set_xticklabels(["zero-shot" if r == "base" else f"+ {r}" for r in rows])
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.2, len(rows) - 0.4)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_xlabel("after training on")
    ax.set_ylabel("score (accuracy / ROUGE-L)")
    ax.set_title(run_title(run, "Score on each task after every stage"), loc="left", fontweight="bold")
    ax.legend(loc="upper center", ncol=len(order), bbox_to_anchor=(0.5, -0.17), frameon=False,
              title="ringed marker = stage that trains that task", title_fontsize=10)
    fig.tight_layout()
    return fig


def plot_heatmap(run):
    rows = ["base"] + run.done
    order = run.order
    M = np.array([[run.R[r][t] for t in order] for r in rows])
    fig, ax = plt.subplots(figsize=(1.6 * len(order) + 2, 0.9 * len(rows) + 2))
    ax.grid(False)
    im = ax.imshow(M, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, pct(M[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if M[i, j] > 0.45 else TEXT, fontweight="bold" if rows[i] == order[j] else "normal")
            if rows[i] == order[j]:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=TEXT, lw=2))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["zero-shot" if r == "base" else f"+ {r}" for r in rows])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("evaluated on")
    ax.set_ylabel("after training on")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, label="score (%)", format=lambda v, _: f"{v * 100:.0f}", shrink=0.8)
    ax.set_title(run_title(run, "Score matrix (boxed = just trained)"), loc="left", pad=62, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_forgetting(run):
    order = run.order
    if len(run.done) < len(order):
        return None
    last = order[-1]
    earlier = order[:-1]
    avg, fgt, bwt = metrics(run.R, order)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(earlier))[::-1]
    for yi, t in zip(y, earlier):
        a, b = run.R[t][t], run.R[last][t]
        c = tcolor(t, order)
        ax.plot([a, b], [yi, yi], color=MUTED, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter([a], [yi], s=140, color=c, zorder=3, edgecolor="white", linewidth=2)
        ax.scatter([b], [yi], s=140, facecolor="white", edgecolor=c, linewidth=2.5, zorder=3)
        ax.text(max(a, b) + 0.025, yi + 0.0, f"{(b - a) * 100:+.0f} pts", va="center", fontsize=12, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(earlier)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(earlier) - 0.4)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_xlabel("score")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], s=100, color=MUTED, label="right after training on the task")
    ax.scatter([], [], s=100, facecolor="white", edgecolor=MUTED, linewidth=2, label=f"after final stage (+ {last})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    ax.set_title(run_title(run, "Forgetting of earlier tasks") +
                 f"\navg final {avg * 100:.1f}%   forgetting {fgt * 100:.1f} pts   BWT {bwt * 100:+.1f} pts",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_cost(run):
    st = [s for s in run.stages if s.runtime_min is not None]
    if not st:
        return None
    names = [s.task for s in st]
    x = np.arange(len(st))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.bar(x, [s.runtime_min for s in st], color=[tcolor(s.task, run.order) for s in st], width=0.6,
           edgecolor="white", linewidth=2)
    for xi, s in zip(x, st):
        a1.text(xi, s.runtime_min, f"{s.runtime_min:.0f}", ha="center", va="bottom", fontsize=11)
    a1.set_xticks(x)
    a1.set_xticklabels(names)
    a1.set_ylabel("training time (min)")
    a1.set_title("Training time per stage", loc="left", fontweight="bold")
    a1.grid(axis="x", visible=False)
    new = [s.n_new for s in st]
    rep = [s.n_replay for s in st]
    a2.bar(x, new, color=SERIES[0], width=0.6, label="new task rows", edgecolor="white", linewidth=2)
    a2.bar(x, rep, bottom=new, color=SERIES[1], width=0.6, label="replay rows", edgecolor="white", linewidth=2)
    for xi, r in zip(x, rep):
        a2.text(xi, new[xi] + r, f"{r}", ha="center", va="bottom", fontsize=11)
    a2.set_xticks(x)
    a2.set_xticklabels(names)
    a2.set_ylabel("training rows")
    a2.set_title("Data per stage", loc="left", fontweight="bold")
    a2.legend(frameon=False, loc="upper right")
    a2.grid(axis="x", visible=False)
    fig.suptitle(run_title(run, ""), y=1.08, fontsize=13, color=MUTED)
    fig.tight_layout()
    return fig


def write_metrics_csv(run, outdir):
    order = run.order
    if len(run.done) < len(order):
        return None
    avg, fgt, bwt = metrics(run.R, order)
    path = os.path.join(outdir, "metrics.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "avg_final", "forgetting", "BWT"] + [f"final_{t}" for t in order] +
                   [f"zeroshot_{t}" for t in order])
        w.writerow([run.name, f"{avg:.4f}", f"{fgt:.4f}", f"{bwt:.4f}"] +
                   [f"{run.R[order[-1]][t]:.4f}" for t in order] + [f"{run.R['base'][t]:.4f}" for t in order])
    return "metrics.csv"


# ------------------------------------------------------------------ comparison plots
def group_runs(runs):
    g = defaultdict(list)
    for r in runs:
        if len(r.done) == len(r.order):
            g[r.config].append(r)
    return g


def plot_cmp_final(groups, order):
    cfgs = list(groups)
    base = next(iter(groups.values()))[0].R["base"]
    fig, ax = plt.subplots(figsize=(1.9 * len(order) + 2, 5.2))
    n = len(cfgs) + 1
    w = 0.8 / n
    x = np.arange(len(order))
    ax.bar(x - 0.4 + w / 2, [base[t] for t in order], w, color="#c9c9c9", label="zero-shot",
           edgecolor="white", linewidth=1.5)
    for i, c in enumerate(cfgs):
        vals = np.array([[r.R[order[-1]][t] for t in order] for r in groups[c]])
        ax.bar(x - 0.4 + w * (i + 1.5), vals.mean(0), w, yerr=vals.std(0) if len(vals) > 1 else None,
               color=SERIES[i % len(SERIES)], label=f"{c} (n={len(vals)})", edgecolor="white", linewidth=1.5,
               capsize=3, error_kw={"ecolor": MUTED})
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_ylabel("score after final stage")
    ax.grid(axis="x", visible=False)
    ax.set_title("Final score on each task, by replay strategy", loc="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=min(4, n), frameon=False)
    fig.tight_layout()
    return fig


def plot_cmp_stage(groups, order):
    fig, ax = plt.subplots(figsize=(9, 5))
    rows = ["base"] + order
    x = np.arange(len(rows))
    for i, c in enumerate(groups):
        vals = np.array([[np.mean([r.R[s][t] for t in order]) for s in rows] for r in groups[c]])
        m, sd = vals.mean(0), vals.std(0)
        col = SERIES[i % len(SERIES)]
        ax.plot(x, m, color=col, marker=MARKERS[i % len(MARKERS)], label=c)
        if len(vals) > 1:
            ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.15, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels(["zero-shot"] + [f"+ {t}" for t in order])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_ylabel("mean score over all tasks")
    ax.set_xlabel("after training on")
    ax.set_title("Average score across tasks after each stage", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_cmp_metrics(groups, order):
    cfgs = list(groups)
    M = {c: np.array([metrics(r.R, order) for r in groups[c]]) for c in cfgs}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, k, (title, note) in zip(axes, range(3), [("Average final score", "higher is better"),
                                                     ("Forgetting", "lower is better"),
                                                     ("Backward transfer (BWT)", "higher is better")]):
        mu = [M[c][:, k].mean() * 100 for c in cfgs]
        sd = [M[c][:, k].std() * 100 if len(M[c]) > 1 else 0 for c in cfgs]
        xs = np.arange(len(cfgs))
        ax.bar(xs, mu, yerr=sd, color=[SERIES[i % len(SERIES)] for i in range(len(cfgs))], width=0.6,
               edgecolor="white", linewidth=2, capsize=3, error_kw={"ecolor": MUTED})
        for xi, v in zip(xs, mu):
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=11)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(cfgs, rotation=20, ha="right")
        ax.set_ylabel("points (%)")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title}\n", loc="left", fontweight="bold")
        ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=10, color=MUTED)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parent", nargs="+", help="results .json file(s) (e.g. random_results_0.02.json), a folder with "
                    "run folders (e.g. .../adapters), or a single run folder")
    ap.add_argument("--out", default=os.path.join(HERE, "plots"), help="output root (default: Model_Visualization/plots)")
    ap.add_argument("--smooth", type=int, default=3, help="moving-average window for loss curves (1 = off)")
    ap.add_argument("--format", default="png", help="comma-separated, e.g. png,pdf,svg")
    args = ap.parse_args()
    formats = [f.strip() for f in args.format.split(",") if f.strip()]

    runs = []
    for p in args.parent:
        if os.path.isfile(p) and p.endswith(".json"):
            runs.append(load_json_run(p))
        else:
            runs += [load_run(d) for d in find_run_dirs(p)]
    if not runs:
        sys.exit(f"no results .json files or run folders (with after_*/results.json) found in {args.parent}")
    written = []

    for run in runs:
        outdir = os.path.join(args.out, run.name)
        print(f"\n{run.name}: stages done {run.done}, log stages {[s.task for s in run.stages]}")
        figs = [("loss_per_stage", plot_loss_per_stage(run, args.smooth)),
                ("loss_all_stages", plot_loss_all(run, args.smooth)),
                ("eval_by_stage", plot_eval_by_stage(run)),
                ("results_heatmap", plot_heatmap(run)),
                ("forgetting", plot_forgetting(run)),
                ("training_cost", plot_cost(run))]
        for name, fig in figs:
            if fig is None:
                print(f"  skipped {name} (missing data)")
                continue
            written += [os.path.join(outdir, f) for f in save(fig, outdir, name, formats)]
        m = write_metrics_csv(run, outdir)
        if m:
            written.append(os.path.join(outdir, m))

    groups = group_runs(runs)
    if len(groups) >= 2:
        order = next(iter(groups.values()))[0].order
        groups = {c: [r for r in rs if r.order == order] for c, rs in groups.items()}
        outdir = os.path.join(args.out, "comparison")
        for name, fig in [("final_scores", plot_cmp_final(groups, order)),
                          ("avg_score_by_stage", plot_cmp_stage(groups, order)),
                          ("forgetting_bwt", plot_cmp_metrics(groups, order))]:
            written += [os.path.join(outdir, f) for f in save(fig, outdir, name, formats)]

    print(f"\nwrote {len(written)} files:")
    for p in written:
        print("  ", os.path.relpath(p))


if __name__ == "__main__":
    main()
