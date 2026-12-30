"""Plot capacity-search and fixed-grid profiling JSON and write a Markdown summary."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import textwrap

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import EngFormatter, FuncFormatter, LogLocator, MaxNLocator, NullFormatter, PercentFormatter


INK = "#183148"
BLUE = "#285c83"
TEAL = "#5fa49d"
RUST = "#a3422f"
GRID = "#dae3e8"
COMPONENTS = {
    "io_ports": ("I/O ports", "", BLUE),
    "support": ("Support $S_C$", " $S_C$", TEAL),
    "temp_workspace": ("Temp workspace", "", "#dfad60"),
    "card_margin": ("Card margin", "", "#c8d1d7"),
}
STATUS = {
    "bracketed": ("Confirmed bracket", ""),
    "right_censored": ("Search cap reached", ""),
    "left_censored": ("OOM before first pass", " OOM"),
    "static_estimate": ("Static / IR estimate", " / IR "),
    "theory_only": ("Theory only", ""),
    "inconclusive": ("Inconclusive", ""),
    "invalid": ("Invalid", ""),
}
POSITIVE = (
    "k_slots", "k_fail_slots", "n_max", "n_pass", "n_fail", "n_evaluated",
    "m_avail_bytes", "m_peak_bytes", "m_peak_estimate_bytes", "t_exec_s",
    "throughput_cells_s",
)
NONNEGATIVE = ("alpha_card", "alpha_card_upper", "alpha_card_pass", "alpha_peak")
GIB = 2**30
STALL_COLORS = {
    "no_instruction": "#a3422f", "imc_miss": "#c6784d", "barrier": "#e0ac60",
    "wait": "#6d9898", "long_scoreboard": "#285c83", "short_scoreboard": "#748cb3",
    "other": "#bbc6ce",
}
STALL_UNITS = {
    "cycles_per_issued_instruction": ("Warp stall cycles / issued instruction", "Warp  / "),
    "cycles_per_issue_active_cycle": ("Warp stall cycles / issue-active cycle", "Warp  / "),
}
TRACE_COLORS = (BLUE, RUST, "#247b74", "#645387", "#83672d")
PRECISION = {
    "fp32": ("Single (FP32)", "FP32"),
    "fp64": ("Double (FP64)", "FP64"),
    "mixed": ("Mixed", ""),
    "other": ("Other", ""),
    "unknown": ("Unknown", ""),
}


def tr(lang, en, zh):
    return en


def precision_label(row, lang):
    value = row.get("precision")
    fields = PRECISION.get(value, PRECISION["unknown"]) if isinstance(value, str) else PRECISION["unknown"]
    return tr(lang, *fields)


def precision_evidence(row, lang):
    return [tr(lang, en, zh) + f"  {row[key]}" for key, en, zh in (
        ("precision_details", "Precision details", ""),
        ("precision_source", "Precision source", ""),
    ) if isinstance(row.get(key), str) and row[key].strip()]


def check_number(value, key, *, zero=False, signed=False):
    if value is None:
        return
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number or null")
    if not signed and (value < 0 or (value == 0 and not zero)):
        raise ValueError(f"{key} has an invalid magnitude")
    if key.startswith("n_") and type(value) is not int:
        raise ValueError(f"{key} must be an integer cell count")


def read_rows(paths):
    rows = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        for row in payload if isinstance(payload, list) else [payload]:
            if not isinstance(row, dict) or not isinstance(row.get("label"), str) or not row["label"].strip():
                raise ValueError(f"{path}: each result needs a nonempty label")
            for key, choices in (
                ("kind", ("operator", "algorithm")), ("scope", ("module", "data")),
                ("measurement_mode", ("gpu", "static")), ("status", STATUS),
            ):
                if row.get(key) not in choices:
                    raise ValueError(f"{path}: invalid {key} for {row['label']}")
            for key in POSITIVE + NONNEGATIVE:
                check_number(row.get(key), key, zero=key in NONNEGATIVE)
            slots = row.get("slots_per_cell") or {}
            if not isinstance(slots, dict):
                raise ValueError(f"{path}: slots_per_cell must be an object")
            for key in COMPONENTS:
                check_number(slots.get(key), key, zero=True)
            check_number(row.get("decomposition_residual_slots"), "decomposition_residual_slots", signed=True)
            rows.append({**row, "slots_per_cell": slots})
    if not rows:
        raise ValueError("Provide at least one result row")
    counts = Counter((row["label"], row["scope"]) for row in rows)
    seen = Counter()
    for row in rows:
        key = row["label"], row["scope"]
        seen[key] += 1
        tag = f"{key[0]} [{key[1]}]"
        row["tag"] = f"{tag} #{seen[key]}" if counts[key] > 1 else tag
    return rows


def read_profiles(paths):
    profiles = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        for row in payload if isinstance(payload, list) else [payload]:
            if not isinstance(row, dict) or row.get("result_type") != "roofline":
                raise ValueError(f"{path}: expected a roofline result object")
            if not isinstance(row.get("label"), str) or not row["label"].strip():
                raise ValueError(f"{path}: each profiling result needs a nonempty label")
            if row.get("kind") not in ("operator", "algorithm"):
                raise ValueError(f"{path}: each profiling result needs an operator or algorithm kind")
            if row.get("status") not in ("complete", "partial", "unavailable"):
                raise ValueError(f"{path}: invalid profiling status")
            row = dict(row, tag=row["label"])
            for key in ("case", "device", "calibration", "metrics", "deep"):
                if row.get(key) is None:
                    row[key] = {}
                if not isinstance(row[key], dict):
                    raise ValueError(f"{path}: {key} must be an object or null")
            for key in ("bandwidth_bytes_s", "bandwidth_low_bytes_s", "bandwidth_high_bytes_s", "peak_flops_s"):
                check_number(row["calibration"].get(key), key)
            for key in (
                "wall_time_s", "active_time_s", "gpu_span_s", "throughput_cells_s", "hbm_read_bytes", "hbm_write_bytes",
                "hbm_bytes", "flops", "arithmetic_intensity", "active_flops_s", "active_hbm_bytes_s",
                "wall_flops_s", "wall_hbm_bytes_s", "theoretical_traffic_bytes", "logical_kernel_launches",
                "equivalent_bandwidth_bytes_s",
            ):
                check_number(row["metrics"].get(key), key, zero=True)
            profiles.append(row)
    if paths and not profiles:
        raise ValueError("Provide at least one profiling result row")
    return profiles


def configure_font(font, lang, rows):
    fonts = {item.name for item in font_manager.fontManager.ttflist}
    has_cjk = lang == "zh" or any(re.search(r"[\u3400-\u9fff]", row["tag"]) for row in rows)
    cjk = next((name for name in (
        "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "PingFang SC",
        "SimHei", "Noto Sans SC", "WenQuanYi Zen Hei",
    ) if name in fonts), None)
    if font and Path(font).is_file():
        font_manager.fontManager.addfont(font)
        font = font_manager.FontProperties(fname=font).get_name()
    elif font and font not in fonts:
        raise ValueError(f"Font {font!r} is unavailable. Supply an installed family or a font file with --font.")
    if has_cjk and not (font or cjk):
        raise ValueError("Chinese text requires a CJK font. Supply its family or file with --font.")
    defaults = [cjk, "DejaVu Sans"] if lang == "zh" else ["DejaVu Sans", cjk]
    mpl.rcParams.update({
        "font.family": [name for name in (font, *defaults) if name],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 11,
        "axes.titleweight": "medium", "axes.labelcolor": INK, "axes.edgecolor": "#91a4b2",
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.unicode_minus": False, "legend.frameon": False, "svg.fonttype": "path",
    })


def gpu_result(row):
    return row["measurement_mode"] == "gpu" and row["status"] in (
        "bracketed", "right_censored", "left_censored",
    )


def pass_count(row):
    if row["status"] == "bracketed":
        return row.get("n_max")
    if row["status"] == "right_censored":
        return row.get("n_pass")
    return None


def pass_efficiency(row):
    if row["status"] == "bracketed":
        return row.get("alpha_card")
    if row["status"] == "right_censored":
        return row.get("alpha_card_pass")
    return None


def fail_count(row):
    if gpu_result(row) and row["status"] != "right_censored":
        return row.get("n_fail")
    return None


def upper_efficiency(row):
    if fail_count(row) is None:
        return None
    value = row.get("alpha_card_upper")
    lower = pass_efficiency(row)
    return value if lower is None or value is None or value >= lower else None


def case_label(row, width):
    return "\n".join(textwrap.wrap(row["tag"], width, break_on_hyphens=False))


def save_pair(fig, output, name, dpi):
    for fmt in ("png", "svg"):
        fig.savefig(output / f"{name}.{fmt}", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_rank(ax, rows, lang):
    qualified = [row for row in rows if pass_efficiency(row) is not None]
    qualified.sort(key=pass_efficiency)
    oom_only = [row for row in rows if pass_efficiency(row) is None and fail_count(row) is not None]
    ax.set_title(tr(lang, "(a) Operator efficiency at confirmed passes", "(a) "), loc="left")
    if not (qualified or oom_only):
        ax.text(.5, .5, tr(lang, "No confirmed passes", ""), ha="center", transform=ax.transAxes)
    maximum = max([1.0] + [max(pass_efficiency(row), upper_efficiency(row) or 0) for row in qualified])
    for y, row in enumerate(qualified):
        value = pass_efficiency(row)
        censored = row["status"] == "right_censored"
        ax.barh(y, value, height=.58, color="white" if censored else BLUE, edgecolor=BLUE,
                hatch="///" if censored else None, linewidth=.8)
        upper = upper_efficiency(row)
        if upper is not None:
            ax.hlines(y, value, upper, color=RUST, linewidth=1.2)
            ax.plot(upper, y, marker="|", color=RUST, markersize=8)
        label = f"{value:.1%}" + (" *" if censored else "")
        ax.text(max(value, upper or 0) + .025 * maximum, y, label, va="center", fontsize=8)
    for y, row in enumerate(oom_only, start=len(qualified)):
        ax.text(.025, y, tr(lang, "OOM before first pass", " OOM"), va="center", fontsize=8, color=RUST)
    ordered = qualified + oom_only
    ax.set_yticks(range(len(ordered)), [f"{row['operator_id']}  {case_label(row, 33)}" for row in ordered])
    if ordered:
        ax.set_ylim(-.55, len(ordered) - .45)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15 * maximum)
    ax.set_xlabel(tr(lang, r"Card efficiency $\alpha_{\mathrm{card}}$", r" $\alpha_{\mathrm{card}}$"))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=.7)
    handles = [Line2D([], [], marker="|", color=RUST,
                      label=tr(lang, "Confirmed OOM bound", " OOM "))]
    if any(row["status"] == "right_censored" for row in qualified):
        handles.append(Patch(facecolor="white", edgecolor=BLUE, hatch="///",
                             label=tr(lang, "* Search cap reached", "* ")))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=8)


def draw_envelope(ax, rows, budget, lang, panel):
    ax.set_title(tr(lang, f"({panel}) Capacity envelope  {budget / GIB:.3f} GiB",
                    f"({panel})   {budget / GIB:.3f} GiB"), loc="left")
    points = defaultdict(list)
    oom_points = defaultdict(list)
    for row in rows:
        k, n = row.get("k_slots"), pass_count(row)
        k_fail = row.get("k_fail_slots")
        if k_fail is None and row.get("k_is_constant") is True:
            k_fail = k
        n_fail = fail_count(row)
        if k and n:
            points[k, n].append(row)
        if k_fail and n_fail:
            oom_points[k_fail, n_fail].append(row)
            ax.plot(k_fail, n_fail, marker="^", color=RUST, markerfacecolor="white", linestyle="none", zorder=5)
            if n and k == k_fail and row.get("k_is_constant") is True:
                ax.vlines(k, n, n_fail, color=RUST, linewidth=.9, zorder=3)
    x_values = [x for x, _ in set(points) | set(oom_points)]
    left, right = min(x_values) / 1.23, max(x_values) * 1.23
    handles = []
    for efficiency, dash in ((1, "-"), (.75, "--"), (.5, "-."), (.25, ":")):
        (line,) = ax.plot([left, right], [efficiency * budget / (4 * x) for x in (left, right)],
                          dash, linewidth=1, color="#677e8c", label=f"{efficiency:.0%}")
        handles.append(line)
    ax.legend(handles=handles, loc="best", title=tr(lang, "Efficiency", ""), ncols=2, fontsize=8)
    ax.set(xscale="log", yscale="log", xlim=(left, right),
           xlabel=tr(lang, r"Lower bound $K_{\mathrm{mod}}$ (slots/cell)",
                     r" $K_{\mathrm{mod}}$/"),
           ylabel=tr(lang, "Reference-grid cells", ""))
    if right / left < 4:
        ax.set_xticks([x for x in MaxNLocator(nbins=6).tick_values(left, right) if left <= x <= right])
    else:
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    for (k, n), members in sorted(points.items()):
        ax.plot(k, n, marker="o", color=BLUE, linestyle="none",
                markerfacecolor=BLUE if any(row["status"] == "bracketed" for row in members) else "white", zorder=4)
        ax.annotate(",".join(str(row["operator_id"]) for row in members), (k, n),
                    xytext=(5, -4), textcoords="offset points", fontsize=7, ha="left", va="top")
    for (k_fail, n_fail), members in sorted(oom_points.items()):
        unpaired = [str(row["operator_id"]) for row in members
                    if pass_count(row) is None or row.get("k_slots") != k_fail]
        if unpaired:
            ax.annotate(",".join(unpaired), (k_fail, n_fail), color=RUST, xytext=(5, 4),
                        textcoords="offset points", fontsize=7, ha="left", va="bottom")
    ax.grid(which="major", color=GRID, linewidth=.7)


def plot_operators(rows, output, lang, dpi):
    rows = [dict(row, operator_id=index) for index, row in enumerate(rows, start=1)]
    groups = {}
    for row in rows:
        budget = row.get("m_avail_bytes")
        fail_has_k = row.get("k_fail_slots") or (row.get("k_is_constant") is True and row.get("k_slots"))
        if budget and ((row.get("k_slots") and pass_count(row)) or (fail_has_k and fail_count(row))):
            groups.setdefault(budget, []).append(row)
    count = 1 + len(groups)
    panels = math.ceil(count / 2)
    height = max(4.0, 1.9 + .38 * len(rows))
    heights = [height] + [3.8] * (panels - 1)
    fig, axes = plt.subplots(panels, min(count, 2), figsize=(11.2 if groups else 6, sum(heights)),
                             height_ratios=heights, squeeze=False, layout="constrained")
    draw_rank(axes.flat[0], rows, lang)
    for index, (budget, members) in enumerate(sorted(groups.items()), start=1):
        draw_envelope(axes.flat[index], members, budget, lang, chr(ord("a") + index))
    for index in range(count, axes.size):
        axes.flat[index].set_visible(False)
    if groups:
        fig.supxlabel(tr(lang, " Confirmed pass    Search cap reached    Confirmed OOM",
                         "            OOM"), fontsize=8)
    save_pair(fig, output, "operator_efficiency", dpi)


def plot_capacity(rows, output, lang, dpi, name):
    fig, ax = plt.subplots(figsize=(max(6.5, 1.12 * len(rows) + 2.5), 4.3), layout="constrained")
    capacity = ax.twinx()
    capacity.patch.set_visible(False)
    capacity.spines["right"].set_visible(True)
    max_eff = 1.0
    for x, row in enumerate(rows):
        value, upper = pass_efficiency(row), upper_efficiency(row)
        censored = row["status"] == "right_censored"
        if value is not None:
            ax.bar(x - .09, value, width=.50, color="white" if censored else BLUE, edgecolor=BLUE,
                   hatch="///" if censored else None, alpha=.94)
        if upper is not None:
            if value is not None:
                ax.vlines(x - .09, value, upper, color=BLUE, linewidth=1)
            ax.plot(x - .09, upper, "_", color=BLUE, markersize=8)
        max_eff = max(max_eff, value or 0, upper or 0)
        n, n_fail = pass_count(row), fail_count(row)
        if n is not None:
            capacity.plot(x + .23, n, "o", color=RUST, markerfacecolor="white" if censored else RUST)
        if n_fail is not None:
            capacity.plot(x + .23, n_fail, "^", color=RUST, markerfacecolor="white")
            if n is not None and n_fail > n:
                capacity.vlines(x + .23, n, n_fail, color=RUST, linewidth=1)
    ax.set(xlim=(-.55, len(rows) - .45), ylim=(0, 1.05 * max_eff),
           ylabel=tr(lang, r"Card efficiency $\alpha_{\mathrm{card}}$", r" $\alpha_{\mathrm{card}}$"))
    capacity.set_ylim(bottom=0)
    capacity.set_ylabel(tr(lang, "Reference-grid cells", ""), color=RUST)
    capacity.tick_params(axis="y", colors=RUST)
    capacity.yaxis.set_major_formatter(EngFormatter(sep=""))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.set_xticks(range(len(rows)), [case_label(row, 18) for row in rows])
    handles = [
        Patch(color=BLUE, label=tr(lang, "Efficiency at pass", "")),
        Line2D([], [], marker="o", color=RUST, linestyle="none", label=tr(lang, "Confirmed pass", "")),
        Line2D([], [], marker="^", markerfacecolor="white", color=RUST, linestyle="none",
               label=tr(lang, "Confirmed OOM", " OOM")),
    ]
    if any(row["status"] == "right_censored" for row in rows):
        handles.append(Patch(facecolor="white", edgecolor=BLUE, hatch="///",
                             label=tr(lang, "Search cap reached", "")))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.02), ncols=2)
    save_pair(fig, output, name, dpi)


def plot_breakdown(rows, output, lang, dpi):
    groups = [group for mode in ("gpu", "static") if (group := [
        row for row in rows if row["measurement_mode"] == mode and
        (gpu_result(row) or row["status"] == "static_estimate") and
        any(row["slots_per_cell"].get(key) is not None for key in COMPONENTS)
    ])]
    if not groups:
        return
    width = max(7, 1.12 * max(map(len, groups)) + 2.5)
    fig, axes = plt.subplots(len(groups), 1, figsize=(width, 3.25 * len(groups) + 1.4),
                             squeeze=False, layout="constrained")
    for ax, group in zip(axes.flat, groups):
        static = group[0]["measurement_mode"] == "static"
        ax.set_title(tr(lang, "Static / IR estimates", " / IR ") if static else
                     tr(lang, "GPU runs  component sources in the table", "GPU   "), loc="left")
        ax.set_xlim(-.65, len(group) - .35)
        for x, row in enumerate(group):
            slots = row["slots_per_cell"]
            baseline, io = row.get("k_slots"), slots.get("io_ports")
            bottom = 0.0
            for key, (_, _, color) in COMPONENTS.items():
                value = slots.get(key)
                if value is not None:
                    ax.bar(x, value, bottom=bottom, width=.66, color=color, edgecolor="white", linewidth=.65,
                           hatch="//" if static else None)
                    bottom += value
            if io is not None:
                ax.hlines(io, x - .31, x + .31, color="white", linewidth=2.5, zorder=4)
                ax.hlines(io, x - .31, x + .31, color=INK, linestyle=":", linewidth=1.1, zorder=5)
            if baseline is not None:
                ax.hlines(baseline, x - .43, x + .43, color=RUST, linestyle="--", linewidth=1.2, zorder=6)
            if any(slots.get(key) is None for key in COMPONENTS) or row.get("decomposition_residual_slots"):
                ax.annotate("?", (x, max(bottom, baseline or 0)), xytext=(0, 4), textcoords="offset points", ha="center")
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.margins(y=.12)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(tr(lang, "FP32-equivalent slots/cell", " FP32  / "))
        ax.set_xticks(range(len(group)), [case_label(row, 18) for row in group])
    handles = [Patch(color=color, label=tr(lang, en, zh)) for en, zh, color in COMPONENTS.values()]
    handles.extend([
        Line2D([], [], color=RUST, linestyle="--", label=tr(lang, "Theoretical baseline", "")),
        Line2D([], [], color=INK, linestyle=":", label=tr(lang, "I/O baseline", "I/O ")),
    ])
    axes.flat[-1].legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.25), ncols=3, fontsize=8)
    fig.supxlabel(tr(lang, "? Incomplete or unreconciled breakdown. Bars show the known contributions.",
                     "? "), fontsize=8)
    save_pair(fig, output, "memory_breakdown", dpi)


def profile_groups(rows, *, stalls=False):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        case, device = row["case"], row["device"]
        comparison = case.get("comparison_key")
        shape = tuple(case.get("shape") or [])
        identity = row.get("capture_identity") or {}
        input_sha, warmup = identity.get("input_sha256"), identity.get("warmup")
        output_key = identity.get("output_sha256")
        proof = case.get("comparison_output_equivalence") or {}
        if proof.get("basis") and output_key and proof.get("candidate_sha256") == output_key:
            output_key = proof.get("baseline_sha256") or output_key
        basis = (row["deep"].get("stall_basis") if stalls else
                 row.get("counter_basis") or (row.get("stages") or {}).get("counters", {}).get("basis"))
        unit = row["deep"].get("stall_unit") if stalls else None
        # A missing comparison identity or normalization basis permits a standalone view.
        required = (comparison, shape, case.get("dtype"), device.get("id"), input_sha, output_key)
        key = (*required, row["kind"], case.get("scope"), case.get("n"), device.get("name"), warmup, unit,
               json.dumps(basis, sort_keys=True))
        uses_profile_counters = stalls or row["metrics"].get("hbm_bytes") is not None
        if not all(required) or warmup is None or (uses_profile_counters and not basis):
            key = (index,)
        groups[key].append(row)
    return list(groups.values())


def profile_caption(row, lang, *, show_counter_precision=True):
    case, device = row["case"], row["device"]
    shape = "  ".join(map(str, case.get("shape") or []))
    fields = [device.get("name"), shape, case.get("scope")]
    if show_counter_precision and case.get("dtype"):
        dtype = str(case["dtype"]).upper()
        fields.append(tr(lang, f"{dtype} counters", f"{dtype} "))
    return "  ".join(str(value) for value in fields if value)


def calibration_lines(rows):
    lines = []
    for row in rows:
        calibration = row["calibration"]
        bandwidth = calibration.get("bandwidth_bytes_s")
        low = calibration.get("bandwidth_low_bytes_s") or bandwidth
        high = calibration.get("bandwidth_high_bytes_s") or bandwidth
        peak = calibration.get("peak_flops_s")
        kinds = calibration.get("bandwidth_kind"), calibration.get("compute_kind")
        bw_kind, compute_kind = kinds
        if not (low and high and low <= high and bw_kind in ("measured", "nominal")):
            low = high = bandwidth = None
        elif not bandwidth or not low <= bandwidth <= high:
            bandwidth = high
        if compute_kind not in ("measured", "nominal"):
            peak = None
        line = (low, bandwidth, high, peak, bw_kind if high else None, compute_kind if peak else None)
        if (high or peak) and line not in lines:
            lines.append(line)
    return lines


def empty_panel(ax, message):
    ax.set_axis_off()
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes)


def draw_roofline(ax, rows, lang):
    ax.set_title(tr(lang, "(a) Active-kernel Roofline", "(a)  Roofline"), loc="left")
    points = []
    for index, row in enumerate(rows, start=1):
        intensity = row["metrics"].get("arithmetic_intensity")
        rate = row["metrics"].get("active_flops_s")
        if intensity and rate:
            points.append((index, intensity, rate / 1e12))
    if not points:
        empty_panel(ax, tr(lang, "Active time and compatible counters required", ""))
        return
    roofs = calibration_lines(rows)
    x_values = [point[1] for point in points]
    x_values.extend(peak / bw for low, _, high, peak, _, _ in roofs for bw in (low, high) if peak and bw)
    left, right = min(x_values) / 1.8, max(x_values) * 1.8
    for roof_index, (low, bandwidth, high, peak, bw_kind, compute_kind) in enumerate(roofs):
        color = TRACE_COLORS[roof_index % len(TRACE_COLORS)]
        ridge_low, ridge_high = (peak / high, peak / low) if high and peak else (None, None)
        ridge = peak / bandwidth if peak and bandwidth else None
        upper_label = tr(lang, "HBM calibrated" if bw_kind == "measured" else "HBM nominal",
                         "HBM " if bw_kind == "measured" else "HBM ")
        peak_label = tr(lang, "Compute calibrated" if compute_kind == "measured" else "Compute nominal",
                        "" if compute_kind == "measured" else "")
        if high:
            stop = ridge or right
            ax.plot([left, stop], [bandwidth * left / 1e12, bandwidth * stop / 1e12],
                    "-" if bw_kind == "measured" else "--", color=color, linewidth=1.3,
                    label=f"{upper_label} {bandwidth / 1e9:g} GB/s")
        if peak:
            ax.plot([ridge or left, right], [peak / 1e12, peak / 1e12],
                    "-" if compute_kind == "measured" else "--", color=color, linewidth=1.3,
                    label=f"{peak_label} {peak / 1e12:g} TFLOP/s")
        if low and low < high:
            xs = [left, ridge_low, ridge_high] if peak else [left, right]
            ceiling = peak or math.inf
            ax.fill_between(xs, [min(low * x, ceiling) / 1e12 for x in xs],
                            [min(high * x, ceiling) / 1e12 for x in xs], color=color, alpha=.12)
            if low != bandwidth:
                stop = ridge_high or right
                ax.plot([left, stop], [low * left / 1e12, low * stop / 1e12],
                        ":", color=color, linewidth=.9, label=f"{low / 1e9:g}{high / 1e9:g} GB/s")
            if high != bandwidth:
                stop = ridge_low or right
                ax.plot([left, stop], [high * left / 1e12, high * stop / 1e12],
                        ":", color=color, linewidth=.9,
                        label=f"{low / 1e9:g}{high / 1e9:g} GB/s" if low == bandwidth else None)
            if peak:
                ax.axvspan(ridge_low, ridge_high, color=color, alpha=.07)
        if ridge:
            ax.axvline(ridge, color=color, linestyle=":", linewidth=.8, alpha=.55)
    point_map = {index: (intensity, rate) for index, intensity, rate in points}
    trace = [point_map.get(index, (math.nan, math.nan)) for index in range(1, len(rows) + 1)]
    ax.plot(*zip(*trace), color=RUST, linestyle="-", linewidth=1.25,
            marker="o", markersize=4.5, zorder=4)
    coincident = defaultdict(list)
    for index, intensity, rate in points:
        coincident[intensity, rate].append(str(index))
    for (intensity, rate), indices in coincident.items():
        ax.annotate(",".join(indices), (intensity, rate), xytext=(4, 4), textcoords="offset points", fontsize=8)
    if roofs:
        ax.legend(loc="best", fontsize=7.5)
    else:
        ax.text(.02, .98, tr(lang, "Hardware roof unavailable", ""),
                va="top", transform=ax.transAxes, fontsize=8)
    ax.set(xscale="log", yscale="log", xlim=(left, right),
           xlabel=tr(lang, "Arithmetic intensity (FLOP/byte)", "FLOP/"),
           ylabel=tr(lang, "Active performance (TFLOP/s)", "TFLOP/s"))
    ax.grid(which="major", color=GRID, linewidth=.7)


def draw_traffic(ax, rows, lang):
    ax.set_title(tr(lang, "(b) HBM traffic and steady throughput", "(b) HBM "), loc="left")
    traffic = [value / 1e9 for row in rows if (value := row["metrics"].get("hbm_bytes")) is not None and value > 0]
    speeds = [row["metrics"].get("throughput_cells_s") for row in rows]
    if not traffic and all(value is None for value in speeds):
        empty_panel(ax, tr(lang, "HBM traffic and throughput unavailable", " HBM "))
        return
    if traffic:
        floor = min(traffic) / 2
        for x, row in enumerate(rows):
            count = row["metrics"].get("hbm_bytes")
            if count is not None and count > 0:
                ax.bar(x, count / 1e9 - floor, bottom=floor, width=.57, color=BLUE, alpha=.9)
            else:
                ax.annotate("?" if count is None else "0", (x, floor), xytext=(0, 4),
                            textcoords="offset points", ha="center", color=BLUE, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylim(floor, max(traffic) * 1.65)
        unit = tr(lang, "GB/step", "GB/") if rows[0]["kind"] == "algorithm" else tr(lang, "GB/call", "GB/")
        ax.set_ylabel(tr(lang, f"HBM read + write ({unit})", f"HBM {unit}"), color=BLUE)
        ax.tick_params(axis="y", colors=BLUE)
        ax.grid(axis="y", which="major", color=GRID, linewidth=.7)
    else:
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.text(.03, .93, tr(lang, "HBM traffic unavailable", " HBM "),
                fontsize=8, transform=ax.transAxes, va="top")
    if any(value is not None for value in speeds):
        speed_ax = ax.twinx()
        speed_ax.spines["right"].set_visible(True)
        speed_ax.patch.set_visible(False)
        speed_ax.plot(range(len(rows)), [value / 1e6 if value is not None else math.nan for value in speeds],
                      marker="D", markersize=4.5, color=RUST, linewidth=1.25)
        speed_ax.set_ylabel(tr(lang, "Throughput (million cells/s)", "/"), color=RUST)
        speed_ax.tick_params(axis="y", colors=RUST)
        speed_ax.set_ylim(0, max([1e-9] + [value / 1e6 for value in speeds if value is not None]) * 1.16)
    ax.set_xlim(-.55, len(rows) - .45)
    ax.set_xticks(range(len(rows)), [f"{index}\n{case_label(row, 12)}" for index, row in enumerate(rows, start=1)])


def plot_profiles(rows, output, lang, dpi):
    if not rows:
        return
    groups = [group for group in profile_groups(rows) if any(
        any(row["metrics"].get(key) is not None for key in ("hbm_bytes", "throughput_cells_s", "active_flops_s"))
        for row in group
    )]
    if not groups:
        fig, (roof, traffic) = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
        draw_roofline(roof, rows, lang)
        draw_traffic(traffic, rows, lang)
        fig.suptitle(tr(lang, "Fixed-grid profiling unavailable  see evidence in the summary",
                        "  "), fontsize=11)
        save_pair(fig, output, "roofline_hbm_throughput", dpi)
        return
    width = max(10.7, 5.6 + .95 * max(map(len, groups)))
    fig, grid = plt.subplots(len(groups), 2, figsize=(width, 4.45 * len(groups)),
                             squeeze=False, layout="constrained")
    for (roof, traffic), group in zip(grid, groups):
        draw_roofline(roof, group, lang)
        draw_traffic(traffic, group, lang)
        caption = profile_caption(group[0], lang)
        if caption:
            roof.text(.0, 1.13, caption, transform=roof.transAxes, fontsize=9, weight="medium")
    save_pair(fig, output, "roofline_hbm_throughput", dpi)


def stall_values(row):
    deep = row["deep"]
    if deep.get("stall_unit") not in STALL_UNITS or not deep.get("stall_basis"):
        return {}
    values = deep.get("stall_cycles_per_instruction") or {}
    if not isinstance(values, dict):
        raise ValueError("stall_cycles_per_instruction must be an object")
    for key, value in values.items():
        check_number(value, key, zero=True)
    return values


def plot_stalls(rows, output, lang, dpi):
    relevant = [row for row in rows if row["deep"].get("status") in ("complete", "partial", "unavailable")]
    groups = [group for group in profile_groups(relevant, stalls=True) if any(
        any(value is not None for value in stall_values(row).values()) for row in group
    )]
    if not groups:
        return
    seen = {key for group in groups for row in group for key, value in stall_values(row).items() if value is not None}
    colors = {key: color for key, color in STALL_COLORS.items() if key in seen}
    colors.update((key, TRACE_COLORS[index % len(TRACE_COLORS)])
                  for index, key in enumerate(sorted(seen.difference(colors))))
    width = max(7, 1.07 * max(map(len, groups)) + 2.4)
    fig, axes = plt.subplots(len(groups), 1, figsize=(width, 3.3 * len(groups) + 1),
                             squeeze=False, layout="constrained")
    for ax, group in zip(axes.flat, groups):
        ax.set_title(profile_caption(group[0], lang), loc="left")
        for x, row in enumerate(group):
            values = stall_values(row)
            bottom = 0.0
            for key, color in colors.items():
                if (value := values.get(key)) is not None:
                    ax.bar(x, value, bottom=bottom, width=.60, color=color, edgecolor="white", linewidth=.5)
                    bottom += value
            complete = row["deep"].get("stall_complete", row["deep"].get("status") == "complete")
            if not complete or any(value is None for value in values.values()) or not values:
                ax.annotate("?", (x, bottom), xytext=(0, 4), textcoords="offset points", ha="center")
        ax.set_xlim(-.65, len(group) - .35)
        ax.margins(y=.16)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(tr(lang, *STALL_UNITS[group[0]["deep"]["stall_unit"]]))
        ax.set_xticks(range(len(group)), [case_label(row, 18) for row in group])
        ax.grid(axis="y", color=GRID, linewidth=.7)
    handles = [Patch(color=color, label=key) for key, color in colors.items()]
    axes.flat[-1].legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.25), ncols=3, fontsize=8)
    fig.supxlabel(tr(lang, "? Missing stall data. Stacks show the available normalized contributions.",
                     "? "), fontsize=8)
    save_pair(fig, output, "warp_stall_breakdown", dpi)


def md_cell(value):
    return str(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def fmt(value, spec):
    return format(value, spec) if value is not None else ""


def table_line(cells):
    return "| " + " | ".join(map(md_cell, cells)) + " |"


def format_profile_summary(rows, lang):
    statuses = {
        "complete": tr(lang, "Complete", ""), "partial": tr(lang, "Partial", ""),
        "unavailable": tr(lang, "Unavailable", ""),
    }
    regions = {
        "bandwidth": tr(lang, "Bandwidth side", ""), "compute": tr(lang, "Compute side", ""),
        "ridge_range": tr(lang, "Within ridge range", ""),
        "undetermined": tr(lang, "Undetermined", ""),
    }
    bottlenecks = {
        "instruction_fetch": tr(lang, "Instruction fetch", ""),
        "bandwidth": tr(lang, "Bandwidth", ""), "compute": tr(lang, "Compute", ""),
    }
    header = tr(
        lang,
        "Case|Grid / device|Numerical precision|Counter precision|Coverage|Kernel launches|Wall time (s)|GPU active time (s)|GPU span (s)|"
        "HBM read (B)|HBM write (B)|HBM total (B)|Theoretical traffic (B)|FLOP|Intensity (FLOP/B)|"
        "Active TFLOP/s|Active GB/s|Wall TFLOP/s|Wall GB/s|Wall cells/s|Equivalent GB/s|Roofline region|Validated bottleneck",
        "||||||s|GPU s|GPU s|"
        "HBM B|HBM B|HBM B|B|FLOP|FLOP/B|"
        " TFLOP/s| GB/s| TFLOP/s| GB/s|/s| GB/s|Roofline |",
    ).split("|")
    lines = ["", f"## {tr(lang, 'Fixed-grid profiling', '')}", "",
             tr(lang, "Timing and counters describe one logical operation or step. The Roofline marker uses active GPU time. "
                "The steady throughput and wall rates include the synchronized wall time. "
                "Equivalent bandwidth divides theoretical traffic by wall time. Counter precision describes the selected hardware counters. "
                "A dash denotes unavailable evidence.",
                "Roofline  GPU "
                ""
                ""), "",
             table_line(header), table_line(["---"] * len(header))]
    for row in rows:
        values = row["metrics"]
        diagnosis = row.get("diagnosis") or {}
        dtype = str(row["case"].get("dtype") or "").upper()
        cells = [row["label"], profile_caption(row, lang, show_counter_precision=False) or "",
                 precision_label(row["case"], lang), dtype, statuses[row["status"]],
                 fmt(values.get("logical_kernel_launches"), ","),
                 fmt(values.get("wall_time_s"), ".5g"), fmt(values.get("active_time_s"), ".5g"),
                 fmt(values.get("gpu_span_s"), ".5g"), *[fmt(values.get(key), ",") for key in (
                     "hbm_read_bytes", "hbm_write_bytes", "hbm_bytes", "theoretical_traffic_bytes", "flops",
                 )], fmt(values.get("arithmetic_intensity"), ".4g")]
        for key, unit in (("active_flops_s", 1e12), ("active_hbm_bytes_s", 1e9),
                          ("wall_flops_s", 1e12), ("wall_hbm_bytes_s", 1e9), ("throughput_cells_s", 1),
                          ("equivalent_bandwidth_bytes_s", 1e9)):
            value = values.get(key)
            cells.append(fmt(value / unit if value is not None else None, ".4g"))
        region = regions.get(diagnosis.get("region"), "")
        confirmed = bottlenecks.get(diagnosis.get("bottleneck"), "") if diagnosis.get("bottleneck_basis") else ""
        lines.append(table_line([*cells, region, confirmed]))
    lines.extend(["", f"### {tr(lang, 'Profiling evidence', '')}", ""])
    for row in rows:
        details = precision_evidence(row["case"], lang)
        calibration = row["calibration"]
        counter_details = "  ".join(str(calibration[key]) for key in (
            "bandwidth_kind", "bandwidth_source", "compute_kind", "compute_source",
        ) if calibration.get(key))
        if counter_details:
            details.append(tr(lang, "Hardware calibration", "") + "  " + counter_details)
        for low, bandwidth, high, peak, _, _ in calibration_lines([row]):
            if high:
                bounds = f"{low / 1e9:g}{high / 1e9:g}" if low < high else f"{high / 1e9:g}"
                details.append(f"{bounds} GB/s")
                if low < high:
                    details.append(tr(lang, "Reference bandwidth", "") + f" {bandwidth / 1e9:g} GB/s")
            if peak:
                details.append(f"{peak / 1e12:g} TFLOP/s")
            if high and peak:
                ridge = f"{peak / high:.4g}{peak / low:.4g}" if low < high else f"{peak / high:.4g}"
                details.append(tr(lang, "Ridge", "") + f" {ridge} FLOP/B")
        if (identity := row["case"].get("comparison_key")):
            details.append(tr(lang, "Comparison identity", "") + f" `{identity}`")
        identity = row.get("capture_identity") or {}
        if (fingerprint := identity.get("fingerprint") or row["case"].get("fingerprint")):
            details.append(tr(lang, "Path fingerprint", "") + f" `{fingerprint}`")
        if (equivalence_basis := (row["case"].get("comparison_output_equivalence") or {}).get("basis")):
            details.append(tr(lang, "Output-equivalence evidence", "") + f"  {equivalence_basis}")
        for stage, record in (row.get("stages") or {}).items():
            for key in ("basis", "detail"):
                if record.get(key):
                    details.append(f"{stage}  {record[key]}")
        if (artifact_dir := row.get("artifact_dir")):
            details.append(tr(lang, "Raw artifacts", "") + f" `{artifact_dir}`")
        if (traffic_basis := row["case"].get("theoretical_traffic_basis")):
            details.append(tr(lang, "Theoretical traffic basis", "") + f"  {traffic_basis}")
        deep = row["deep"]
        if deep.get("status"):
            details.append(tr(lang, "Warp stall stage", "Warp ") + f" {deep['status']}")
        if deep.get("stall_basis"):
            details.append(tr(lang, "Stall basis", "") + f"  {deep['stall_basis']}")
        if (cpi := deep.get("smsp_cpi")) is not None:
            details.append(f"SMSP CPI {cpi:.3g}")
        for key, en, zh in (
            ("issue_active_fraction", "Issue active", ""),
            ("achieved_occupancy", "Achieved occupancy", ""),
        ):
            if (value := deep.get(key)) is not None:
                details.append(tr(lang, en, zh) + f" {value:.2%}")
        if (cache := deep.get("instruction_cache")):
            details.append(tr(lang, "Instruction cache", "")
                           + f" {cache['bytes']:,} B  {cache['basis']}  {cache['source']}")
        diagnosis = row.get("diagnosis") or {}
        if (utilization := diagnosis.get("compute_utilization")) is not None:
            details.append(tr(lang, "Compute utilization", "") + f" {utilization:.2%}")
        if diagnosis.get("ridge_sensitive"):
            details.append(tr(lang, "Roofline region depends on the calibrated bandwidth endpoint",
                              "Roofline "))
        if diagnosis.get("bottleneck") in bottlenecks and (basis := diagnosis.get("bottleneck_basis")):
            details.append(tr(lang, "Bottleneck evidence", "") + f"  {basis}")
        if (triggers := diagnosis.get("deep_triggers")):
            details.append(tr(lang, "Deep profiling triggers", "") + "  " + ", ".join(map(str, triggers)))
        comparison = diagnosis.get("comparison") or {}
        if comparison.get("status") == "comparable":
            details.append(tr(lang, "Paired comparison", "") + f" {comparison.get('label')}  "
                           + f"HBM {comparison['hbm_relative_change']:+.2%}  "
                           + tr(lang, "wall time", "") + f" {comparison['wall_relative_change']:+.2%}")
        details.extend(item for item in (row.get("diagnostics") or []) if item not in details)
        lines.append(f"- **{md_cell(row['label'])}**  " + ("  ".join(map(md_cell, details)) or ""))
    measured_stalls = [(row, stall_values(row)) for row in rows if stall_values(row)]
    if measured_stalls:
        keys = sorted({key for _, values in measured_stalls for key in values},
                      key=lambda key: list(STALL_COLORS).index(key) if key in STALL_COLORS else len(STALL_COLORS))
        lines += ["", tr(lang, "Warp stall measurements by denominator.", " Warp "), "",
                  table_line([tr(lang, "Case", ""), tr(lang, "Unit", ""), *keys]),
                  table_line(["---"] * (len(keys) + 2))]
        lines.extend(table_line([row["label"], tr(lang, *STALL_UNITS[row["deep"]["stall_unit"]]),
                                 *[fmt(values.get(key), ".4g") for key in keys]])
                     for row, values in measured_stalls)
    return lines


def write_summary(rows, output, lang, profiles=()):
    if not rows:
        lines = [f"# {tr(lang, 'GPU profiling summary', 'GPU ')}", *format_profile_summary(profiles, lang)]
        (output / "memory_efficiency_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    def gib(value):
        return fmt(value / GIB if value is not None else None, ".3f")

    headers = tr(
        lang,
        "Case|Scale|Numerical precision|Outcome|K (slots/cell)|N max|N fail|N evaluated|Card efficiency|OOM bound|Peak efficiency|"
        "Peak (GiB)|IR estimate (GiB)|Components (GiB)|Available (GiB)|I/O|Support|Temp|Margin|Time (s)|Cells/s|Bottleneck rank / diagnosis",
        "||||K / |N max|N fail| N||OOM ||"
        "GiB|IR GiB|GiB|GiB|I/O||||s| / s|",
    ).split("|")
    lines = [f"# {tr(lang, 'GPU memory efficiency', 'GPU ')}", "",
             tr(lang, "I/O, Support, Temp and Margin are in FP32-equivalent slots per reference cell. "
                "A dash denotes an unavailable metric. A starred efficiency belongs to a confirmed pass at the search cap. "
                "OOM whiskers span confirmed pass and OOM endpoints in efficiency coordinates. "
                "A complete I/O, support and temporary component subtotal uses the component basis shown below.",
                "I/O FP32 "
                "OOM "
                " I/O"), "",
             "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        measured = gpu_result(row)
        scale = tr(lang, "Operator", "") if row["kind"] == "operator" else tr(lang, "Algorithm", "")
        efficiency = pass_efficiency(row) if measured else None
        card = fmt(efficiency, ".2%")
        if efficiency is not None and row["status"] == "right_censored":
            card += " *"
        n = row.get("n_evaluated")
        resident = [row["slots_per_cell"].get(key) for key in ("io_ports", "support", "temp_workspace")]
        subtotal = sum(resident) * 4 * n if n and row.get("component_complete") and None not in resident else None
        diagnosis = "  ".join(str(value) for value in (row.get("bottleneck_rank"), row.get("bottleneck"))
                               if value is not None) or ""
        cells = [
            row["tag"], scale, precision_label(row, lang), tr(lang, *STATUS[row["status"]]), fmt(row.get("k_slots"), ".4g"),
            fmt(row.get("n_max") if measured and row["status"] == "bracketed" else None, ",d"),
            fmt(fail_count(row), ",d"), fmt(row.get("n_evaluated"), ",d"), card,
            fmt(upper_efficiency(row), ".2%"), fmt(row.get("alpha_peak") if measured else None, ".2%"),
            gib(row.get("m_peak_bytes") if measured else None), gib(row.get("m_peak_estimate_bytes")), gib(subtotal),
            gib(row.get("m_avail_bytes") if row["measurement_mode"] == "gpu" else None),
            *[fmt(row["slots_per_cell"].get(key), ".3g") for key in COMPONENTS],
            fmt(row.get("t_exec_s") if measured else None, ".4g"),
            fmt(row.get("throughput_cells_s") if measured else None, ".4g"), diagnosis,
        ]
        lines.append("| " + " | ".join(map(md_cell, cells)) + " |")
    lines.extend(["", f"## {tr(lang, 'Measurement details', '')}", ""])
    for row in rows:
        details = [md_cell(value) for value in precision_evidence(row, lang)]
        for key, en, zh in (
            ("gpu_name", "GPU", "GPU"), ("component_kind", "component kind", ""),
            ("component_basis", "component basis", ""),
            ("card_margin_basis", "card margin basis", ""),
            ("calibration_basis", "budget calibration", ""),
            ("static_basis", "static estimate basis", ""),
            ("peak_kind", "peak source", ""), ("io_slots_basis", "I/O basis", "I/O "),
            ("decomposition_residual_slots", "decomposition residual (slots/cell)", " / "),
            ("stopping_reason", "search stop", ""), ("reason", "status detail", ""),
            ("k_fail_slots", "K at OOM (slots/cell)", "OOM  K / "),
        ):
            if row.get(key) is not None:
                details.append(f"{tr(lang, en, zh)} `{md_cell(row[key])}`")
        if row["status"] == "right_censored" and pass_count(row) is not None:
            details.append(tr(lang, "verified pass", "") + f" {pass_count(row):,}")
        details.extend(md_cell(item) for item in row.get("diagnostics", []))
        if details:
            lines.append(f"- **{md_cell(row['tag'])}**  " + "  ".join(details))
    if profiles:
        lines.extend(format_profile_summary(profiles, lang))
    (output / "memory_efficiency_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="*", help="Capacity-search JSON result objects or arrays")
    parser.add_argument("--roofline", type=Path, nargs="+", action="extend", default=[],
                        metavar="REPORT", help="Fixed-grid profiling JSON result objects or arrays")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lang", choices=("en",), default="en")
    parser.add_argument("--font", help="Installed font family or path to a font file")
    parser.add_argument("--dpi", type=int, default=450, help="PNG resolution (default 450)")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if not args.results and not args.roofline:
        parser.error("Provide capacity-search results or use --roofline.")
    try:
        rows = read_rows(args.results) if args.results else []
        profiles = read_profiles(args.roofline)
        configure_font(args.font, args.lang, rows + profiles)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_summary(rows, args.output_dir, args.lang, profiles)
        operators = [row for row in rows if gpu_result(row) and row["kind"] == "operator"]
        algorithms = [row for row in rows if gpu_result(row) and row["kind"] == "algorithm"]
        if len(operators) > 1:
            plot_operators(operators, args.output_dir, args.lang, args.dpi)
        if algorithms:
            plot_capacity(algorithms, args.output_dir, args.lang, args.dpi, "algorithm_efficiency")
        elif operators:
            plot_capacity(operators, args.output_dir, args.lang, args.dpi, "module_capacity")
        plot_breakdown(rows, args.output_dir, args.lang, args.dpi)
        plot_profiles(profiles, args.output_dir, args.lang, args.dpi)
        plot_stalls(profiles, args.output_dir, args.lang, args.dpi)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
