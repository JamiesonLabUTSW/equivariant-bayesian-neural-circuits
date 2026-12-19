"""Figure 15. Dale's-Law Conductance LIF (AMPA vs. Slow NMDA) & End-to-End BPTT Emergent Hubs (Wave 5 Exp 15)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/biohpc/exp15"
OUT = ROOT / "figures/biohpc/fig_biohpc_15_lif_and_bptt_hubs"

NAVY = "#12263A"
TEAL = "#0E7C7B"
BLUE = "#2563EB"
CORAL = "#D95F02"
CRIMSON = "#C0392B"
GOLD = "#D97706"
SLATE = "#64748B"
GRID = "#DCE2E7"


def main():
    d = json.loads((DATA / "exp15_lif_bptt_results.json").read_text())
    pa = d["part_a"]
    pb = d["part_b"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": NAVY,
    })

    fig = plt.figure(figsize=(14.6, 9.0), dpi=300)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28, top=0.915, bottom=0.075, left=0.07, right=0.935)

    # Panel A: Dale's-Law Conductance LIF — AMPA (5 ms) vs Slow NMDA (80 ms): 16x Neuron-Count Savings
    ax = fig.add_subplot(gs[0, 0])
    a1 = {(r["synapse"], r["M"]): r for r in pa["rows"] if r["test"] == "A1"}
    c2 = {(c["synapse"], c["M"]): c for c in pa["contrasts"]}
    ms_all = [1, 4, 16, 64, 256]
    ms_a2 = [4, 16, 64, 256]

    d_ampa = [a1[("AMPA", m)]["bump_median_drift_deg"] for m in ms_all]
    d_nmda = [a1[("NMDA", m)]["bump_median_drift_deg"] for m in ms_all]
    r_ampa = [c2[("AMPA", m)]["min_common_strict"] * 100.0 for m in ms_a2]
    r_nmda = [c2[("NMDA", m)]["min_common_strict"] * 100.0 for m in ms_a2]

    l1 = ax.plot(ms_a2, r_nmda, color=TEAL, marker="D", linewidth=2.4, markersize=6.5, label="NMDA (80 ms) min common-route recall (%) — 96.9% at M=16!")
    l2 = ax.plot(ms_a2, r_ampa, color=CRIMSON, marker="o", linewidth=2.2, markersize=6.0, label="AMPA (5 ms) min common-route recall (%) — 96.9% at M=256")
    ax.annotate("16× fewer neurons!\n(M=16 NMDA = M=256 AMPA)", xy=(16, 96.9), xytext=(22, 34),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=7.8, fontweight="bold", color=TEAL,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#99F6E4", alpha=0.92))
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms_all)
    ax.set_xticklabels([str(m) for m in ms_all], fontsize=8.8, fontweight="semibold")
    ax.set_ylim(-5, 146)
    ax.set_xlabel("LIF E-neurons per orientation bin M (64×M E-cells/ring + PV pool)", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("4-ring min common-route strict recall (%)", fontsize=9.1, fontweight="bold")

    ax2 = ax.twinx()
    l3 = ax2.plot(ms_all, d_ampa, color=CORAL, marker="^", linestyle="--", linewidth=1.8, markersize=5.5, label="AMPA 2 s drift (°): 75.3° → 4.2°")
    l4 = ax2.plot(ms_all, d_nmda, color=BLUE, marker="s", linestyle="--", linewidth=1.9, markersize=5.5, label="NMDA 2 s drift (°): 3.3° → 0.27° (15–23× ↓)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.15, 750)
    ax2.set_ylabel("2 s median phase drift (° , log)", fontsize=9.1, fontweight="bold", color=BLUE)
    ax2.tick_params(axis="y", labelcolor=BLUE)
    ax2.spines["top"].set_visible(False)

    ax.set_title("A. Conductance LIF: Slow NMDA Cuts Drift 15–23× & Neuron Count 16×", fontsize=10.1, fontweight="bold", loc="left", pad=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.9, loc="upper left")

    # Panel B: 6-Ring Conductance LIF DH6 vs Star6 (M=64, NMDA, 32 Seeds)
    ax = fig.add_subplot(gs[0, 1])
    a3_sum = {(r["topology"], r["status"]): r["nonidentity_strict_recall"] * 100.0 for r in pa["A3"]["summary"]}
    a3_3254 = {(r["topology"], r["status"]): r for r in pa["A3"]["rows"] if r["target"] == "3254"}
    cats = ["Star6\n(5 edges, ν=1)", "DoubleHub DH6\n(9 edges, ν=2)"]
    xb = np.arange(len(cats))
    wb = 0.28
    int_v = [a3_sum[("Star6", "intact")], a3_sum[("DH6", "intact")]]
    les_v = [a3_sum[("Star6", "hub0_lesion")], a3_sum[("DH6", "hub0_lesion")]]
    locks = [a3_3254[("Star6", "intact")]["t_converge_ms"], a3_3254[("DH6", "intact")]["t_converge_ms"]]

    b1 = ax.bar(xb - wb / 2, int_v, width=wb, color=NAVY, label="Intact S₄ non-identity strict recall (%)")
    b2 = ax.bar(xb + wb / 2, les_v, width=wb, color=TEAL, label="Hub-0 lesioned strict recall (%)")
    for b, v in zip(b1, int_v):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
    for b, v in zip(b2, les_v):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=CRIMSON if v < 10 else TEAL)

    ax2 = ax.twinx()
    ax2.plot(xb, locks, color=CORAL, marker="D", markersize=9.0, linewidth=2.4, label="Double-swap (23)(45) lock time (ms)")
    ax2.annotate(f"{locks[0]:.0f} ms\n(6 serial layers)", xy=(0, locks[0]), xytext=(34, 8), textcoords="offset points",
                 ha="center", fontsize=8.0, fontweight="bold", color=CORAL)
    ax2.annotate(f"{locks[1]:.0f} ms\n(3 parallel layers,\n2.49× faster!)", xy=(1, locks[1]), xytext=(-86, -6), textcoords="offset points",
                 ha="center", fontsize=7.8, fontweight="bold", color=CORAL,
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#FDBA74", alpha=0.95))
    ax2.set_ylim(0, 1950)
    ax2.set_ylabel("Double-swap (23)(45) lock time (ms)", fontsize=9.1, fontweight="bold", color=CORAL)
    ax2.tick_params(axis="y", labelcolor=CORAL)
    ax2.spines["top"].set_visible(False)

    ax.text(
        0.98, 0.05,
        "DH6 under Hub-0 lesion:\n• 98.8% S₄ recall (30/32 on double-swap)\n• Gracefully falls back to serial 1,452 ms",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#6EE7B7"),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=9.0, fontweight="semibold")
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 140)
    ax.set_ylabel("Strict physical-vacancy recall (%)", fontsize=9.2, fontweight="bold")
    ax.set_title("B. Conductance-LIF 6-Ring DH6: 2.49× Speedup & 98.8% Lesion Survival", fontsize=10.0, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3, loc="upper right")

    # Panel C: Zero-Hand-Coded-Relay BPTT — Emergent Jamming Inversion (K=N=3) & Spontaneous Hub Rescue (K=3, N=4)
    ax = fig.add_subplot(gs[1, 0])
    cells = {(c["K"], c["N"], c["graph"], c["p_drop"], c["silence"]): c for c in pb["cells"]}
    c_specs = [
        ((3, 3, "all", 0.0, 0.0), "3-Ring Jammed\n(All-to-all)"),
        ((3, 3, "local", 0.0, 0.0), "3-Ring Jammed\n(Local P3)"),
        ((3, 4, "all", 0.0, 0.0), "4-Ring +1 Free\n(All, sil=0)"),
        ((3, 4, "local", 0.0, 0.0), "4-Ring +1 Free\n(Local, sil=0)"),
        ((3, 4, "local", 0.0, 0.1), "4-Ring +1 Free\n(Local, sil=0.1)"),
    ]
    xc = np.arange(len(c_specs))
    wc = 0.25
    acc_321 = [cells[k]["evaluation"]["intact"]["by_target"]["321"]["joint_accuracy"] * 100.0 for k, _ in c_specs]
    acc_cyc = [0.5 * (cells[k]["evaluation"]["intact"]["by_target"]["231"]["joint_accuracy"] + cells[k]["evaluation"]["intact"]["by_target"]["312"]["joint_accuracy"]) * 100.0 for k, _ in c_specs]
    hub_les = [cells[k]["evaluation"]["dominant_lesion"]["mean"]["joint_accuracy"] * 100.0 if "dominant_lesion" in cells[k]["evaluation"] else np.nan for k, _ in c_specs]

    ax.bar(xc - wc, acc_321, width=wc * 0.92, color=CRIMSON, alpha=0.88, label="Outer swap 321 joint recall (%)")
    ax.bar(xc, acc_cyc, width=wc * 0.92, color=BLUE, alpha=0.88, label="3-cycle (231/312) joint recall (%)")
    ax.bar(xc + wc, [0 if np.isnan(v) else v for v in hub_les], width=wc * 0.92, color=SLATE, alpha=0.82, label="Silence uncued hub at test (%)")

    for i, (a3, ac, hl) in enumerate(zip(acc_321, acc_cyc, hub_les)):
        ax.text(xc[i] - wc - 0.03, a3 + 1.8, f"{a3:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=CRIMSON)
        ax.text(xc[i] + 0.03, ac + 1.8, f"{ac:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=BLUE)
        if not np.isnan(hl):
            ax.text(xc[i] + wc + 0.02, hl + 1.8, f"{hl:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=SLATE)
    ax.annotate("Emergent BPTT\njamming inversion!\n(+68 pp / +54 pp)", xy=(0.5, 42), xytext=(0.45, 108),
                ha="center", fontsize=7.6, fontweight="bold", color=CRIMSON)
    ax.text(
        0.98, 0.34,
        "Spontaneous hub recruitment (zero relays):\n"
        "• 50–65% of learned weight on hub spokes\n"
        "• sil=0.1 keeps 100% 321 & clears hub\n"
        "  at readout (Δamp 0.192 → 0.023)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in c_specs], fontsize=8.0, fontweight="semibold")
    ax.set_ylim(0, 134)
    ax.set_ylabel("Held-out circular joint recall (%)", fontsize=9.2, fontweight="bold")
    ax.set_title("C. Zero-Relay BPTT: Emergent Jamming Inversion & Spontaneous Hub", fontsize=10.0, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3, loc="upper right")

    # Panel D: Zero-Relay BPTT 6-Ring (S4) Under Single-Hub Dropout (p_drop=0.0 vs 0.25)
    ax = fig.add_subplot(gs[1, 1])
    d_specs = [
        ((4, 6, "local", 0.0, 0.0), "Local+2Hubs\n(p_drop=0)"),
        ((4, 6, "local", 0.25, 0.0), "Local+2Hubs\n(p_drop=0.25)"),
        ((4, 6, "all", 0.0, 0.0), "All-to-All\n(p_drop=0)"),
        ((4, 6, "all", 0.25, 0.0), "All-to-All\n(p_drop=0.25)"),
    ]
    xd = np.arange(len(d_specs))
    wd = 0.25
    d_int = [cells[k]["evaluation"]["intact"]["mean"]["joint_accuracy"] * 100.0 for k, _ in d_specs]
    d_dom = [cells[k]["evaluation"]["dominant_lesion"]["mean"]["joint_accuracy"] * 100.0 for k, _ in d_specs]
    d_bth = [cells[k]["evaluation"]["both_lesion"]["mean"]["joint_accuracy"] * 100.0 for k, _ in d_specs]
    d_bal = [cells[k]["wiring"]["hub_balance_index"] for k, _ in d_specs]

    ax.bar(xd - wd, d_int, width=wd * 0.92, color=NAVY, label="Intact S₄ angular recall (%)")
    ax.bar(xd, d_dom, width=wd * 0.92, color=TEAL, label="Dominant-hub lesioned recall (%)")
    ax.bar(xd + wd, d_bth, width=wd * 0.92, color=GOLD, alpha=0.86, label="Both-hubs lesioned recall (%)")
    for i, (vi, vd, vb, bl) in enumerate(zip(d_int, d_dom, d_bth, d_bal)):
        ax.text(xd[i] - wd - 0.02, vi + 1.8, f"{vi:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
        ax.text(xd[i] + 0.04, vd + 1.8, f"{vd:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL)
        ax.text(xd[i] + wd + 0.02, vb + 1.8, f"{vb:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#92400E")

    ax.annotate("+74.2 pp\nlesion survival\n(bal 0.72→0.89)", xy=(1.04, 98.0), xytext=(0.42, 120),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), ha="center", fontsize=7.4, fontweight="bold", color=TEAL)
    ax.text(
        0.54, 0.34,
        "Honest amplitude caveat:\n"
        "• Dropout lifts angular survival 18%→92%,\n"
        "  but amplitude-supported recall stays\n"
        "  13% without Part A bistability",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF7ED", edgecolor="#FDBA74", alpha=0.95),
    )
    ax.set_xticks(xd)
    ax.set_xticklabels([f"{lbl}\n(bal={bl:.2f})" for (_, lbl), bl in zip(d_specs, d_bal)], fontsize=7.8, fontweight="semibold")
    ax.set_ylim(0, 148)
    ax.set_ylabel("Held-out S₄ joint angular recall (%)", fontsize=9.2, fontweight="bold")
    ax.set_title("D. Zero-Relay BPTT 6-Ring Dropout: Dual-Hub Balancing (+74 pp)", fontsize=10.0, fontweight="bold", loc="left", pad=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.2, loc="upper right")

    fig.suptitle(
        "Wave-5 BioHPC Exp 15 · Dale's-Law Conductance LIF (Slow NMDA 16× Savings, DH6 2.49×) & Zero-Relay BPTT Emergent Hubs (A100 GPU)",
        fontsize=11.9,
        fontweight="bold",
        color=NAVY,
        y=0.972,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved {OUT.with_suffix('.png')} and {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
