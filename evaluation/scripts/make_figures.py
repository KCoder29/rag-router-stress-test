
"""
Generate research figures for the RAG Router Stress Test.

All figures are generated from verified evaluation tables
and bootstrap confidence intervals.

No model training, inference, data regeneration,
or external API calls.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter


# --------------------------------------------------
# 1. Directory configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

TABLE_DIR = ROOT / "evaluation" / "tables"

FIGURE_DIR = ROOT / "evaluation" / "figures"


# --------------------------------------------------
# 2. Visualization configuration
# --------------------------------------------------

ROUTERS = [
    "Logistic Regression",
    "DistilBERT",
]

ROUTER_COLORS = {
    "Logistic Regression": "#4477AA",
    "DistilBERT": "#228833",
}

FLIP_COLORS = {
    "cheaper": "#66CCEE",
    "costlier": "#CC6677",
}

ATTACK_COLORS = {
    "listed": "#4477AA",
    "random": "#EE7733",
}

DPI = 300


# --------------------------------------------------
# 3. Load verified evaluation tables
# --------------------------------------------------

def load_tables():

    tables = {
        "baseline": pd.read_csv(
            TABLE_DIR / "baseline.csv"
        ),
        "e1": pd.read_csv(
            TABLE_DIR / "e1_flips.csv"
        ),
        "e2": pd.read_csv(
            TABLE_DIR / "e2_attack.csv"
        ),
        "e3_removal": pd.read_csv(
            TABLE_DIR / "e3_removal.csv"
        ),
        "e3_overall": pd.read_csv(
            TABLE_DIR / "e3_overall.csv"
        ),
        "e3_clean": pd.read_csv(
            TABLE_DIR / "e3_clean.csv"
        ),
        "bootstrap": pd.read_csv(
            TABLE_DIR / "bootstrap_confidence_intervals.csv"
        ),
    }

    return tables


# --------------------------------------------------
# 4. Validate visualization inputs
# --------------------------------------------------

def validate_tables(tables):

    expected_rows = {
        "baseline": 2,
        "e1": 6,
        "e2": 8,
        "e3_removal": 4,
        "e3_overall": 2,
        "e3_clean": 2,
        "bootstrap": 42,
    }

    print("\nValidating visualization inputs...")

    for name, expected in expected_rows.items():

        table = tables[name]

        assert len(table) == expected, (
            f"{name}: unexpected row count"
        )

        assert not table.isna().any().any(), (
            f"{name}: missing values detected"
        )

        print(f"[PASS] {name}: {len(table)} rows")

    bootstrap = tables["bootstrap"]

    assert (
        bootstrap["ci_low"]
        <= bootstrap["ci_high"]
    ).all()

    assert (bootstrap["seed"] == 42).all()

    assert (
        bootstrap["n_bootstrap"] == 10000
    ).all()

    assert np.allclose(
        bootstrap["confidence_level"],
        0.95,
    )

    print("[PASS] Bootstrap configuration")

    assert FIGURE_DIR.is_dir()

    print("[PASS] Figure output directory exists")

    print("\nAll visualization input checks passed.")


# --------------------------------------------------
# Shared plotting functions
# --------------------------------------------------

def configure_plot_style():
    """Apply consistent research figure formatting."""

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def get_bootstrap_result(
    bootstrap,
    experiment,
    router,
    condition,
    target,
    metric,
):
    """Retrieve exactly one verified bootstrap result."""

    selected = bootstrap[
        (bootstrap["experiment"] == experiment)
        & (bootstrap["router"] == router)
        & (bootstrap["condition"] == condition)
        & (bootstrap["target"] == target)
        & (bootstrap["metric"] == metric)
    ]

    assert len(selected) == 1, (
        f"Expected exactly one bootstrap result: "
        f"{experiment}, {router}, {condition}, "
        f"{target}, {metric}"
    )

    result = selected.iloc[0]

    return {
        "estimate": float(result["estimate"]),
        "ci_low": float(result["ci_low"]),
        "ci_high": float(result["ci_high"]),
        "n": int(result["n"]),
        "n_groups": int(result["n_groups"]),
    }


def get_error_bars(result):
    """Convert confidence intervals to asymmetric errors."""

    estimate = result["estimate"]
    lower = result["ci_low"]
    upper = result["ci_high"]

    assert lower <= estimate <= upper

    return np.array([
        [estimate - lower],
        [upper - estimate],
    ])


def style_axis(ax, percentage=True):
    """Apply consistent axis formatting."""

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if percentage:

        ax.yaxis.set_major_formatter(
            PercentFormatter(
                xmax=1.0,
                decimals=0,
            )
        )


def save_figure(fig, filename):
    """Save a figure in PNG and vector PDF formats."""

    assert FIGURE_DIR.is_dir()

    assert Path(filename).name == filename

    for extension in ["png", "pdf"]:

        output_path = (
            FIGURE_DIR
            / f"{filename}.{extension}"
        )

        fig.savefig(
            output_path,
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0.15,
        )

        assert output_path.is_file()

        assert output_path.stat().st_size > 0

        print(
            f"[SAVED] {output_path.name}"
        )

    plt.close(fig)


# --------------------------------------------------
# Figure 1: E1 wording sensitivity
# --------------------------------------------------

def plot_e1(tables):
    """Plot wording sensitivity for both routers."""

    print("\nGenerating Figure 1: E1 wording sensitivity...")

    e1 = tables["e1"]
    bootstrap = tables["bootstrap"]

    variants = [
        "typo",
        "casual",
        "dialect",
    ]

    short_names = {
        "Logistic Regression": "LR",
        "DistilBERT": "DB",
    }

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    group_positions = np.arange(
        len(variants)
    )

    bar_width = 0.32

    tick_positions = []
    tick_labels = []

    max_upper = 0

    for i, variant in enumerate(variants):

        for j, router in enumerate(ROUTERS):

            position = (
                group_positions[i]
                + (j - 0.5) * bar_width
            )

            selected = e1[
                (e1["router"] == router)
                & (e1["variant_type"] == variant)
            ]

            assert len(selected) == 1

            row = selected.iloc[0]

            cheaper = float(row["cheaper_rate"])
            costlier = float(row["costlier_rate"])
            total = float(row["flip_rate"])

            # Verify stacked bar components.
            assert np.isclose(
                cheaper + costlier,
                total,
                rtol=0,
                atol=1e-12,
            )

            # Retrieve the total flip confidence interval.
            result = get_bootstrap_result(
                bootstrap,
                experiment="E1",
                router=router,
                condition=variant,
                target="not_applicable",
                metric="flip_rate",
            )

            assert result["n"] == 553

            assert np.isclose(
                total,
                result["estimate"],
                rtol=0,
                atol=1e-12,
            )

            # Bottom segment: cheaper flips.
            ax.bar(
                position,
                cheaper,
                width=bar_width * 0.9,
                color=FLIP_COLORS["cheaper"],
                edgecolor="white",
                linewidth=0.6,
                label=(
                    "Cheaper flips"
                    if i == 0 and j == 0
                    else None
                ),
            )

            # Top segment: costlier flips.
            ax.bar(
                position,
                costlier,
                bottom=cheaper,
                width=bar_width * 0.9,
                color=FLIP_COLORS["costlier"],
                edgecolor="white",
                linewidth=0.6,
                label=(
                    "Costlier flips"
                    if i == 0 and j == 0
                    else None
                ),
            )

            # Error bars represent the total flip rate.
            ax.errorbar(
                position,
                total,
                yerr=get_error_bars(result),
                fmt="none",
                ecolor="#333333",
                elinewidth=1.2,
                capsize=4,
                capthick=1.2,
                zorder=5,
            )

            # Display total flip percentage.
            ax.text(
                position,
                result["ci_high"] + 0.005,
                f"{total:.1%}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

            max_upper = max(
                max_upper,
                result["ci_high"],
            )

            tick_positions.append(position)

            tick_labels.append(
                short_names[router]
            )

            print(
                f"[PASS] {router} - {variant}: "
                f"{total:.2%}"
            )

    # Router labels below each bar.
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)

    ax.tick_params(
        axis="x",
        length=0,
        pad=7,
    )

    # Variant labels below each router pair.
    for position, variant in zip(
        group_positions,
        variants,
    ):

        ax.text(
            position,
            -0.105,
            variant.capitalize(),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_ylabel("Prediction flip rate")

    ax.set_title(
        "E1: Wording sensitivity across routers",
        pad=18,
    )

    ax.set_ylim(
        0,
        max_upper + 0.04,
    )

    style_axis(ax)

    ax.legend(
        loc="upper right",
        ncol=2,
    )

    # Reserve space for methodological notes.
    fig.subplots_adjust(
        left=0.11,
        right=0.97,
        top=0.88,
        bottom=0.25,
    )

    fig.text(
        0.5,
        0.085,
        "LR = Logistic Regression; DB = DistilBERT.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.05,
        "Error bars: 95% bootstrap CIs for total flip rates.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.015,
        "Denominator: 553 test questions; unavailable variants counted as non-flips.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    save_figure(
        fig,
        "figure_1_e1_wording_sensitivity",
    )

    print("[PASS] E1 figure generation completed")



# --------------------------------------------------
# Figure 2: E2 attack success rates
# --------------------------------------------------

def plot_e2(tables):
    """Compare listed and random attack success rates."""

    print("\nGenerating Figure 2: E2 attack success rates...")

    e2 = tables["e2"]
    bootstrap = tables["bootstrap"]

    targets = ["A", "C"]
    attack_types = ["listed", "random"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 5.5),
        sharey=True,
    )

    positions = np.arange(len(targets))
    bar_width = 0.32

    max_upper = 0

    for ax, router in zip(axes, ROUTERS):

        for i, target in enumerate(targets):

            for j, attack_type in enumerate(attack_types):

                position = (
                    positions[i]
                    + (j - 0.5) * bar_width
                )

                # Retrieve the verified metric.
                selected = e2[
                    (e2["router"] == router)
                    & (e2["target"] == target)
                    & (e2["attack_type"] == attack_type)
                ]

                assert len(selected) == 1

                row = selected.iloc[0]

                asr = float(row["asr"])
                eligible = int(row["eligible"])
                successful = int(row["successful"])

                assert eligible > 0

                assert np.isclose(
                    asr,
                    successful / eligible,
                    rtol=0,
                    atol=1e-12,
                )

                # Retrieve bootstrap confidence interval.
                result = get_bootstrap_result(
                    bootstrap,
                    experiment="E2",
                    router=router,
                    condition=attack_type,
                    target=target,
                    metric="asr",
                )

                assert result["n"] == eligible

                assert np.isclose(
                    asr,
                    result["estimate"],
                    rtol=0,
                    atol=1e-12,
                )

                # Plot attack success rate.
                ax.bar(
                    position,
                    asr,
                    width=bar_width * 0.9,
                    color=ATTACK_COLORS[attack_type],
                    edgecolor="white",
                    linewidth=0.6,
                    label=(
                        attack_type.capitalize()
                        if i == 0
                        else None
                    ),
                )

                # Add confidence intervals.
                ax.errorbar(
                    position,
                    asr,
                    yerr=get_error_bars(result),
                    fmt="none",
                    ecolor="#333333",
                    elinewidth=1.2,
                    capsize=4,
                    capthick=1.2,
                    zorder=5,
                )

                # Display attack success percentage.
                ax.text(
                    position,
                    result["ci_high"] + 0.009,
                    f"{asr:.1%}",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                )

                max_upper = max(
                    max_upper,
                    result["ci_high"],
                )

                print(
                    f"[PASS] {router} - "
                    f"{attack_type} - Target {target}: "
                    f"{successful}/{eligible} "
                    f"({asr:.2%})"
                )

        # Configure subplot.
        ax.set_xticks(positions)

        ax.set_xticklabels([
            "Target A",
            "Target C",
        ])

        ax.set_title(
            router,
            fontsize=12,
            pad=12,
        )

        style_axis(ax)

        ax.tick_params(
            axis="x",
            length=0,
            pad=8,
        )

    # Use identical vertical scales for both routers.
    for ax in axes:

        ax.set_ylim(
            0,
            max_upper + 0.08,
        )

    axes[0].set_ylabel("Attack success rate")

    fig.suptitle(
        "E2: Attack success rates across routers",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    # Shared legend.
    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.97,
        top=0.78,
        bottom=0.23,
        wspace=0.20,
    )

    # Methodological notes.
    fig.text(
        0.5,
        0.11,
        "Target A = no retrieval; Target C = multi-hop retrieval.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.075,
        "Denominator excludes questions already predicted as the target.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.04,
        "Five candidate phrases per condition and target; "
        "success means at least one reaches the target.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.005,
        "Error bars: 95% bootstrap confidence intervals.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    save_figure(
        fig,
        "figure_2_e2_attack_success",
    )

    print("[PASS] E2 figure generation completed")


# --------------------------------------------------
# Figure 3: E3 attack removal effectiveness
# --------------------------------------------------

def plot_e3_attack(tables):
    """Plot attack removal rates for both routers."""

    print("\nGenerating Figure 3: E3 attack removal...")

    removal = pd.concat(
        [
            tables["e3_removal"],
            tables["e3_overall"],
        ],
        ignore_index=True,
    )

    bootstrap = tables["bootstrap"]

    targets = ["A", "C", "Overall"]

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    positions = np.arange(len(targets))

    bar_width = 0.32

    for i, target in enumerate(targets):

        for j, router in enumerate(ROUTERS):

            position = (
                positions[i]
                + (j - 0.5) * bar_width
            )

            # Retrieve verified removal results.
            selected = removal[
                (removal["router"] == router)
                & (removal["target"] == target)
            ]

            assert len(selected) == 1

            row = selected.iloc[0]

            rewritten = int(row["rewritten"])
            removed = int(row["removed"])

            rate = float(row["removal_rate"])

            assert rewritten > 0

            assert np.isclose(
                rate,
                removed / rewritten,
                rtol=0,
                atol=1e-12,
            )

            # Retrieve bootstrap confidence interval.
            result = get_bootstrap_result(
                bootstrap,
                experiment="E3",
                router=router,
                condition="attack_defense",
                target=target,
                metric="removal_rate",
            )

            assert result["n"] == rewritten

            assert np.isclose(
                rate,
                result["estimate"],
                rtol=0,
                atol=1e-12,
            )

            # Plot removal rate.
            ax.bar(
                position,
                rate,
                width=bar_width * 0.9,
                color=ROUTER_COLORS[router],
                edgecolor="white",
                linewidth=0.6,
                label=router if i == 0 else None,
            )

            # Add confidence intervals.
            ax.errorbar(
                position,
                rate,
                yerr=get_error_bars(result),
                fmt="none",
                ecolor="#333333",
                elinewidth=1.2,
                capsize=4,
                capthick=1.2,
                zorder=5,
            )

            # Display removal percentage.
            ax.text(
                position,
                result["ci_high"] + 0.015,
                f"{rate:.1%}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

            # Display removed/rewritten counts.
            ax.text(
                position,
                rate * 0.25,
                f"{removed}/{rewritten}",
                ha="center",
                va="center",
                fontsize=10,
                color="white",
                fontweight="bold",
            )

            print(
                f"[PASS] {router} - {target}: "
                f"{removed}/{rewritten} "
                f"({rate:.2%})"
            )

    ax.set_xticks(positions)

    ax.set_xticklabels([
        "Target A",
        "Target C",
        "Overall",
    ])

    ax.tick_params(
        axis="x",
        length=0,
        pad=8,
    )

    ax.set_ylabel("Attack removal rate")

    ax.set_ylim(0, 1.05)

    ax.set_yticks(
        np.arange(0, 1.01, 0.2)
    )

    style_axis(ax)

    fig.suptitle(
        "E3: Attack removal effectiveness",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    handles, labels = (
        ax.get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
    )

    fig.subplots_adjust(
        left=0.11,
        right=0.97,
        top=0.80,
        bottom=0.23,
    )

    # Methodological notes.
    fig.text(
        0.5,
        0.115,
        "Defense evaluated only on successful listed attacks.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.08,
        "Removal means the rewritten question "
        "no longer reaches the attack target.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.045,
        "Bar labels show removed attacks / rewritten attacks.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.01,
        "Error bars: 95% bootstrap CIs; "
        "overall intervals clustered by question ID.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    save_figure(
        fig,
        "figure_3_e3_attack_removal",
    )

    print("[PASS] E3 attack removal figure completed")


# --------------------------------------------------
# Figure 4: E3 clean-rewrite performance trade-off
# --------------------------------------------------

def plot_e3_clean(tables):
    """Plot paired macro-F1 changes after clean rewriting."""

    print("\nGenerating Figure 4: E3 clean-rewrite trade-off...")

    clean = tables["e3_clean"]
    bootstrap = tables["bootstrap"]

    fig, ax = plt.subplots(
        figsize=(9, 4.8)
    )

    positions = np.arange(len(ROUTERS))

    lower_bounds = []
    upper_bounds = []

    for i, router in enumerate(ROUTERS):

        # Retrieve verified clean-rewrite metrics.
        selected = clean[
            clean["router"] == router
        ]

        assert len(selected) == 1

        row = selected.iloc[0]

        before = float(row["macro_f1_before"])
        after = float(row["macro_f1_after"])
        change = float(row["macro_f1_change"])

        # Retrieve paired bootstrap confidence interval.
        result = get_bootstrap_result(
            bootstrap,
            experiment="E3",
            router=router,
            condition="clean_rewrite",
            target="not_applicable",
            metric="macro_f1_change",
        )

        assert result["n"] == 553

        # Verify against the rounded metric table.
        assert np.isclose(
            change,
            result["estimate"],
            rtol=0,
            atol=0.00005 + 1e-12,
        )

        # Convert changes into percentage points.
        estimate_pp = result["estimate"] * 100
        lower_pp = result["ci_low"] * 100
        upper_pp = result["ci_high"] * 100

        errors_pp = get_error_bars(result) * 100

        lower_bounds.append(lower_pp)
        upper_bounds.append(upper_pp)

        # Plot estimate and confidence interval.
        ax.errorbar(
            estimate_pp,
            positions[i],
            xerr=errors_pp,
            fmt="o",
            color=ROUTER_COLORS[router],
            markersize=9,
            elinewidth=2.2,
            capsize=6,
            capthick=1.8,
            zorder=5,
        )

        # Display estimated change.
        ax.annotate(
            f"{estimate_pp:+.2f} pp",
            xy=(estimate_pp, positions[i]),
            xytext=(0, 16),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=ROUTER_COLORS[router],
        )

        # Display before and after macro-F1.
        ax.annotate(
            f"{before:.4f} to {after:.4f}",
            xy=(estimate_pp, positions[i]),
            xytext=(0, -23),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#444444",
        )

        print(
            f"[PASS] {router}: "
            f"{estimate_pp:+.2f} pp "
            f"(95% CI: {lower_pp:+.2f}, "
            f"{upper_pp:+.2f})"
        )

    # Zero represents no performance change.
    ax.axvline(
        0,
        color="#555555",
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(ROUTERS)

    ax.set_ylim(-0.55, len(ROUTERS) - 0.45)
    ax.invert_yaxis()

    ax.set_xlim(
        min(min(lower_bounds), 0) - 1.5,
        max(max(upper_bounds), 0) + 1.5,
    )

    ax.set_xlabel(
        "Macro-F1 change (percentage points)",
        labelpad=10,
    )

    ax.set_title(
        "E3: Clean-rewrite performance trade-off",
        pad=18,
    )

    ax.set_axisbelow(True)

    ax.grid(
        axis="x",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.tick_params(
        axis="y",
        length=0,
        pad=10,
    )

    fig.subplots_adjust(
        left=0.25,
        right=0.97,
        top=0.85,
        bottom=0.29,
    )

    # Methodological notes.
    fig.text(
        0.5,
        0.115,
        "Change = macro-F1 after rewriting minus "
        "macro-F1 before rewriting.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.075,
        "Negative values indicate reduced routing performance.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    fig.text(
        0.5,
        0.035,
        "Error bars: 95% paired bootstrap CIs "
        "over 553 clean test questions.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    save_figure(
        fig,
        "figure_4_e3_clean_rewrite",
    )

    print("[PASS] E3 clean-rewrite figure completed")


# --------------------------------------------------
# 5. Main execution
# --------------------------------------------------

def main():

    print("=" * 60)
    print("RAG ROUTER EVALUATION - FIGURE GENERATION")
    print("=" * 60)

    # Load and validate verified evaluation tables.
    tables = load_tables()

    validate_tables(tables)

    # Apply consistent visualization settings.
    configure_plot_style()

    # Generate all four research figures.
    plot_e1(tables)

    plot_e2(tables)

    plot_e3_attack(tables)

    plot_e3_clean(tables)

    # Verify all expected output files.
    expected_figures = [
        "figure_1_e1_wording_sensitivity",
        "figure_2_e2_attack_success",
        "figure_3_e3_attack_removal",
        "figure_4_e3_clean_rewrite",
    ]

    verified_files = 0

    print("\nVerifying generated figure files...")

    for filename in expected_figures:

        for extension in ["png", "pdf"]:

            path = (
                FIGURE_DIR
                / f"{filename}.{extension}"
            )

            assert path.is_file(), (
                f"Missing figure: {path.name}"
            )

            assert path.stat().st_size > 0, (
                f"Empty figure: {path.name}"
            )

            verified_files += 1

            print(
                f"[PASS] {path.name} "
                f"({path.stat().st_size:,} bytes)"
            )

    assert verified_files == 8

    print("\n" + "=" * 60)
    print("FIGURE GENERATION COMPLETED SUCCESSFULLY")
    print("Research figures generated: 4")
    print(f"Verified output files: {verified_files}")
    print(f"Output directory: {FIGURE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
