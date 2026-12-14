import json
import os
import statistics
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "benchmark_history.json")
OUT_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(OUT_DIR, exist_ok=True)

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#E2E8F0",
})

COLOR_FULL = "#1D4ED8"       # Royal blue
COLOR_BASE = "#94A3B8"       # Slate gray
COLOR_DELTA_POS = "#15803D"  # Emerald green
COLOR_DELTA_NEG = "#B91C1C"  # Crimson

BENCH_ORDER = ["HOTPOTQA", "AMBIGNQ", "MS_MARCO"]
BENCH_LABELS = {
    "HOTPOTQA": "HotpotQA\n(Multi-Hop)",
    "AMBIGNQ": "AmbigNQ\n(Ambiguous)",
    "MS_MARCO": "MS MARCO\n(Telegraphic)",
}
BENCH_SHORT = {
    "HOTPOTQA": "HotpotQA",
    "AMBIGNQ": "AmbigNQ",
    "MS_MARCO": "MS MARCO",
}


def load_rows():
    with open(JSON_PATH, encoding="utf-8") as f:
        return json.load(f)


def filter_rows(rows, bm, mode):
    return [r for r in rows if r["benchmark_name"] == bm and r["system_mode"] == mode]


def parse_tools(row):
    t = row.get("refiner_tools")
    if isinstance(t, str):
        try:
            t = json.loads(t)
        except Exception:
            t = [t] if t else []
    if not t:
        return "(nessuno)"
    # Primary tool chosen (all single-element in our runs)
    return t[0]


def classify_source(row):
    ctx = str(row.get("retrieved_context") or "").lower()
    has_local = "documento locale" in ctx
    has_web = (
        "wikipedia result" in ctx
        or "duckduckgo" in ctx
        or "web search" in ctx
        or "http://" in ctx
        or "https://" in ctx
    )
    if has_local and has_web:
        return "Hybrid (Local + Web)"
    if has_local:
        return "Local KB Only"
    if has_web:
        return "Web Live Only"
    return "Other/Empty"


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# CHART 1: Semantic Accuracy FULL vs BASELINE (+ Macro Average & Delta Badges)
# ---------------------------------------------------------------------------
def chart_01_semantic_accuracy(rows):
    labels = [BENCH_LABELS[b] for b in BENCH_ORDER] + ["Media Globale\n(90 query)"]
    full_vals = []
    base_vals = []
    for bm in BENCH_ORDER:
        rf = filter_rows(rows, bm, "full")
        rb = filter_rows(rows, bm, "baseline")
        full_vals.append(sum(1 for r in rf if r["is_correct"]) / len(rf) * 100)
        base_vals.append(sum(1 for r in rb if r["is_correct"]) / len(rb) * 100)
    full_vals.append(float(np.mean(full_vals)))
    base_vals.append(float(np.mean(base_vals)))

    x = np.arange(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=300)
    style_axes(ax, "y")

    bars_f = ax.bar(x - w / 2, full_vals, width=w, color=COLOR_FULL, label="FULL (Hybrid Local KB + Web)", zorder=3, edgecolor="white", linewidth=0.8)
    bars_b = ax.bar(x + w / 2, base_vals, width=w, color=COLOR_BASE, label="BASELINE (Local KB Only)", zorder=3, edgecolor="white", linewidth=0.8)

    # Subtle separator before Global Average
    ax.axvline(2.5, color="#CBD5E1", linestyle=":", linewidth=1.2, zorder=1)

    for bf, bb, fv, bv in zip(bars_f, bars_b, full_vals, base_vals):
        ax.text(bf.get_x() + bf.get_width() / 2, fv + 1.5, f"{fv:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10, color=COLOR_FULL)
        ax.text(bb.get_x() + bb.get_width() / 2, bv + 1.5, f"{bv:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#475569")
        delta = fv - bv
        top_y = max(fv, bv) + 8.5
        ax.text(
            (bf.get_x() + bf.get_width() / 2 + bb.get_x() + bb.get_width() / 2) / 2,
            top_y,
            f"Δ +{delta:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=COLOR_DELTA_POS,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#DCFCE7", edgecolor="#86EFAC", linewidth=0.9),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("Semantic Accuracy (LLM-as-a-Judge) [%]")
    ax.set_ylim(0, 88)
    ax.set_title("Confronto Semantic Accuracy: Sistema FULL (Ibrido) vs BASELINE (Locale)", pad=14)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "01_semantic_accuracy_full_vs_baseline.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CHART 2: Multi-Metric Profile per Benchmark (3 subplots)
# ---------------------------------------------------------------------------
def chart_02_multi_metric(rows):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300, sharey=True)

    for ax, bm in zip(axes, BENCH_ORDER):
        rf = filter_rows(rows, bm, "full")
        rb = filter_rows(rows, bm, "baseline")

        has_rouge = all(r.get("rouge_l") is not None for r in rf) and all(r.get("rouge_l") is not None for r in rb)
        metric_defs = [
            ("Sem.\nAcc", lambda rs: sum(1 for r in rs if r["is_correct"]) / len(rs) * 100),
            ("Lex.\nAcc", lambda rs: sum(1 for r in rs if r["lexical_accuracy"]) / len(rs) * 100),
            ("F1", lambda rs: sum(r["f1_score"] or 0 for r in rs) / len(rs) * 100),
            ("EM", lambda rs: sum(r["exact_match"] or 0 for r in rs) / len(rs) * 100),
        ]
        if has_rouge:
            metric_defs.append(("ROUGE-L", lambda rs: sum(r["rouge_l"] or 0 for r in rs) / len(rs) * 100))
        metric_defs.append(("Hit\nRate", lambda rs: sum(r["hit"] or 0 for r in rs) / len(rs) * 100))

        m_labels = [m[0] for m in metric_defs]
        f_vals = [m[1](rf) for m in metric_defs]
        b_vals = [m[1](rb) for m in metric_defs]

        x = np.arange(len(m_labels))
        w = 0.36
        style_axes(ax, "y")

        bf = ax.bar(x - w / 2, f_vals, width=w, color=COLOR_FULL, label="FULL (Hybrid)", zorder=3, edgecolor="white")
        bb = ax.bar(x + w / 2, b_vals, width=w, color=COLOR_BASE, label="BASELINE (Local)", zorder=3, edgecolor="white")

        for bar, v in zip(bf, f_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COLOR_FULL)
        for bar, v in zip(bb, b_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, color="#475569")

        ax.set_xticks(x)
        ax.set_xticklabels(m_labels, fontsize=9)
        ax.set_title(BENCH_SHORT[bm], pad=10)
        ax.set_ylim(0, 82)

    axes[0].set_ylabel("Punteggio [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=10)
    fig.suptitle("Profilo Multi-Metrica per Benchmark: FULL vs BASELINE (N=30 query ciascuno)", fontsize=13.5, fontweight="bold", y=1.05)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(OUT_DIR, "02_multi_metric_comparison.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CHART 3: Refiner Tool Specialization (100% stacked horizontal/vertical bars)
# ---------------------------------------------------------------------------
def chart_03_refiner_tools(rows):
    tool_order = [
        ("decompose_query", "decompose_query (Least-to-Most)", "#2563EB"),
        ("rewrite_query", "rewrite_query (Rewrite-Retrieve-Read)", "#F59E0B"),
        ("expand_query", "expand_query (Query2doc)", "#10B981"),
        ("keep_query_unchanged", "keep_query_unchanged", "#8B5CF6"),
        ("(nessuno)", "Diretto al Planner (nessun tool)", "#CBD5E1"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, sharey=True)
    mode_titles = [
        ("full", "Modalità FULL (Hybrid Local + Web)"),
        ("baseline", "Modalità BASELINE (Local KB Only)"),
    ]

    for ax, (mode, title) in zip(axes, mode_titles):
        style_axes(ax, "y")
        x = np.arange(len(BENCH_ORDER))
        bottoms = np.zeros(len(BENCH_ORDER))

        for t_key, t_label, t_color in tool_order:
            pcts = []
            counts = []
            for bm in BENCH_ORDER:
                rs = filter_rows(rows, bm, mode)
                c = sum(1 for r in rs if parse_tools(r) == t_key)
                counts.append(c)
                pcts.append(c / len(rs) * 100)
            bars = ax.bar(x, pcts, bottom=bottoms, width=0.52, color=t_color, label=t_label, zorder=3, edgecolor="white", linewidth=0.9)
            for idx, (bar, p, c) in enumerate(zip(bars, pcts, counts)):
                if p >= 9.0:
                    txt_color = "#0F172A" if t_color in ("#CBD5E1", "#F59E0B") else "white"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bottoms[idx] + p / 2,
                        f"{p:.0f}%\n({c})",
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        fontweight="bold",
                        color=txt_color,
                    )
            bottoms += np.array(pcts)

        ax.set_xticks(x)
        ax.set_xticklabels([BENCH_LABELS[b] for b in BENCH_ORDER], fontsize=10)
        ax.set_title(title, pad=10)
        ax.set_ylim(0, 108)

    axes[0].set_ylabel("Distribuzione Scelta Tool Refiner [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=9.3)
    fig.suptitle("Specializzazione Agentica del Query Refiner per Benchmark", fontsize=13.5, fontweight="bold", y=0.99)

    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    out = os.path.join(OUT_DIR, "03_refiner_tool_specialization.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CHART 4: Hybrid Retrieval Source Mix in FULL Mode
# ---------------------------------------------------------------------------
def chart_04_hybrid_sources(rows):
    src_order = [
        ("Local KB Only", "Solo Local KB", "#0EA5E9"),
        ("Hybrid (Local + Web)", "Fusione Ibrida (Local KB + Web)", "#1D4ED8"),
        ("Web Live Only", "Solo Web Live", "#F97316"),
    ]

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=300)
    style_axes(ax, "y")

    x = np.arange(len(BENCH_ORDER))
    bottoms = np.zeros(len(BENCH_ORDER))

    for s_key, s_label, s_color in src_order:
        pcts = []
        counts = []
        for bm in BENCH_ORDER:
            rs = filter_rows(rows, bm, "full")
            c = sum(1 for r in rs if classify_source(r) == s_key)
            counts.append(c)
            pcts.append(c / len(rs) * 100)
        bars = ax.bar(x, pcts, bottom=bottoms, width=0.48, color=s_color, label=s_label, zorder=3, edgecolor="white", linewidth=1.0)
        for idx, (bar, p, c) in enumerate(zip(bars, pcts, counts)):
            if p >= 10.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottoms[idx] + p / 2,
                    f"{p:.1f}%\n({c}/30)",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="white",
                )
            elif p >= 5.5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottoms[idx] + p / 2,
                    f"{p:.1f}% ({c}/30)",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="white",
                )
        bottoms += np.array(pcts)

    ax.set_xticks(x)
    ax.set_xticklabels([BENCH_LABELS[b] for b in BENCH_ORDER], fontsize=10.5)
    ax.set_ylabel("Quota di Query [%]")
    ax.set_ylim(0, 110)
    ax.set_title("Selezione Dinamica delle Fonti di Retrieval in Modalità FULL (Adaptive-RAG)", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9.8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "04_hybrid_retrieval_sources_full.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CHART 5: Convergence (Planning Cycles) & Execution Latency
# ---------------------------------------------------------------------------
def chart_05_convergence_and_latency(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Left panel: % queries resolved at Cycle 1 vs Cycles 2-3 vs Cycle 4 (limit)
    groups = []
    for bm in BENCH_ORDER:
        groups.append((bm, "full", f"{BENCH_SHORT[bm]}\nFULL"))
        groups.append((bm, "baseline", f"{BENCH_SHORT[bm]}\nBASE"))

    x = np.arange(len(groups))
    c1_pct, c23_pct, c4_pct = [], [], []
    for bm, mode, _ in groups:
        rs = filter_rows(rows, bm, mode)
        n = len(rs)
        c1_pct.append(sum(1 for r in rs if r["num_planning"] == 1) / n * 100)
        c23_pct.append(sum(1 for r in rs if r["num_planning"] in (2, 3)) / n * 100)
        c4_pct.append(sum(1 for r in rs if r["num_planning"] >= 4) / n * 100)

    style_axes(ax1, "y")
    b1 = ax1.bar(x, c1_pct, width=0.58, color="#10B981", label="1 ciclo (convergenza immediata)", zorder=3, edgecolor="white")
    b2 = ax1.bar(x, c23_pct, bottom=c1_pct, width=0.58, color="#F59E0B", label="2–3 cicli (Self-RAG retry riuscito)", zorder=3, edgecolor="white")
    b3 = ax1.bar(x, c4_pct, bottom=np.array(c1_pct) + np.array(c23_pct), width=0.58, color="#EF4444", label="4 cicli (limite massimo raggiunto)", zorder=3, edgecolor="white")

    for i in range(len(groups)):
        if c1_pct[i] >= 10:
            ax1.text(x[i], c1_pct[i] / 2, f"{c1_pct[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        if c23_pct[i] >= 10:
            ax1.text(x[i], c1_pct[i] + c23_pct[i] / 2, f"{c23_pct[i]:.0f}%", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=8.5)
        if c4_pct[i] >= 10:
            ax1.text(x[i], c1_pct[i] + c23_pct[i] + c4_pct[i] / 2, f"{c4_pct[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)

    ax1.axvline(1.5, color="#CBD5E1", linestyle=":", linewidth=1.1)
    ax1.axvline(3.5, color="#CBD5E1", linestyle=":", linewidth=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[2] for g in groups], fontsize=8.8)
    ax1.set_ylabel("Quota di Query [%]")
    ax1.set_ylim(0, 112)
    ax1.set_title("Convergenza del Grafo (Cicli di Planning)", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8.8)

    # Right panel: Mean & Median Execution Time per Query
    style_axes(ax2, "y")
    xb = np.arange(len(BENCH_ORDER))
    w = 0.34
    f_means, b_means, f_meds, b_meds = [], [], [], []
    for bm in BENCH_ORDER:
        tf = [r["execution_time_sec"] for r in filter_rows(rows, bm, "full")]
        tb = [r["execution_time_sec"] for r in filter_rows(rows, bm, "baseline")]
        f_means.append(statistics.mean(tf))
        b_means.append(statistics.mean(tb))
        f_meds.append(statistics.median(tf))
        b_meds.append(statistics.median(tb))

    bf = ax2.bar(xb - w / 2, f_means, width=w, color=COLOR_FULL, label="FULL — Media (s)", zorder=3, edgecolor="white")
    bb = ax2.bar(xb + w / 2, b_means, width=w, color=COLOR_BASE, label="BASELINE — Media (s)", zorder=3, edgecolor="white")
    ax2.scatter(xb - w / 2, f_meds, color="#FDE047", edgecolor="#0F172A", s=58, zorder=5, marker="D", label="Mediana (s)")
    ax2.scatter(xb + w / 2, b_meds, color="#FDE047", edgecolor="#0F172A", s=58, zorder=5, marker="D")

    for bar, m_val, med_val in zip(bf, f_means, f_meds):
        ax2.text(bar.get_x() + bar.get_width() / 2, max(m_val, med_val) + 8, f"{m_val:.0f}s\n(med {med_val:.0f}s)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=COLOR_FULL)
    for bar, m_val, med_val in zip(bb, b_means, b_meds):
        ax2.text(bar.get_x() + bar.get_width() / 2, max(m_val, med_val) + 8, f"{m_val:.0f}s\n(med {med_val:.0f}s)", ha="center", va="bottom", fontsize=8.2, color="#475569")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([BENCH_LABELS[b] for b in BENCH_ORDER], fontsize=10)
    ax2.set_ylabel("Tempo per Query [secondi] (Workers=6)")
    ax2.set_ylim(0, 355)
    ax2.set_title("Latenza Media e Mediana per Query", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.8)

    fig.suptitle("Analisi di Efficienza e Convergenza: FULL vs BASELINE", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.14, 1, 0.93])
    out = os.path.join(OUT_DIR, "05_planning_cycles_and_latency.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CHART 6: Retrieval Hit vs Semantic Accuracy (Error Analysis)
# ---------------------------------------------------------------------------
def chart_06_hit_vs_accuracy(rows):
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    style_axes(ax, "y")

    categories = []
    acc_hit1 = []
    acc_hit0 = []
    n_hit1 = []
    n_hit0 = []

    for bm in BENCH_ORDER:
        for mode in ["full", "baseline"]:
            rs = filter_rows(rows, bm, mode)
            h1 = [r for r in rs if r["hit"]]
            h0 = [r for r in rs if not r["hit"]]
            categories.append(f"{BENCH_SHORT[bm]}\n({mode.upper()})")
            acc_hit1.append(sum(1 for r in h1 if r["is_correct"]) / len(h1) * 100 if h1 else 0)
            acc_hit0.append(sum(1 for r in h0 if r["is_correct"]) / len(h0) * 100 if h0 else 0)
            n_hit1.append(len(h1))
            n_hit0.append(len(h0))

    x = np.arange(len(categories))
    w = 0.36

    b1 = ax.bar(x - w / 2, acc_hit1, width=w, color="#0D9488", label="Hit = 1 (gold trovata nel contesto)", zorder=3, edgecolor="white")
    b0 = ax.bar(x + w / 2, acc_hit0, width=w, color="#F43F5E", label="Hit = 0 (gold non letterale nel contesto)", zorder=3, edgecolor="white")

    for bar, v, n in zip(b1, acc_hit1, n_hit1):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F766E")
    for bar, v, n in zip(b0, acc_hit0, n_hit0):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#BE123C")

    ax.axvline(1.5, color="#CBD5E1", linestyle=":", linewidth=1.1)
    ax.axvline(3.5, color="#CBD5E1", linestyle=":", linewidth=1.1)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.5)
    ax.set_ylabel("Semantic Accuracy Condizionata [%]")
    ax.set_ylim(0, 108)
    ax.set_title("Error Analysis: Semantic Accuracy condizionata al Retrieval Hit (Hit=1 vs Hit=0)", pad=12)
    ax.legend(loc="upper right", fontsize=9.5)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "06_hit_vs_accuracy_error_analysis.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main():
    rows = load_rows()
    outputs = [
        chart_01_semantic_accuracy(rows),
        chart_02_multi_metric(rows),
        chart_03_refiner_tools(rows),
        chart_04_hybrid_sources(rows),
        chart_05_convergence_and_latency(rows),
        chart_06_hit_vs_accuracy(rows),
    ]
    print("Generated charts:")
    for p in outputs:
        print(f"  {p} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
