
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILES = {
    "MC2D": "MC2DResult/MC_2D_test_results_seed_*.csv",
    "TD WITHOUT EF 2D": "TDResult2D/TD_2D_test_results_seed_*.csv",
    "TD_EF 2D": "TDEFResult2D/TD_Early_Feedback_2D_test_results_seed_*.csv",
}

OUTPUT_DIR = "test_analysis2D"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# METRICS
# ============================================================

METRICS = [
    "utilization",
    "optimality_gap",
    "packing_density",
    "stability",
]

DISPLAY_NAMES = {
    "utilization": "Volume Utilization",
    "optimality_gap": "Optimality Gap",
    "packing_density": "Packing Density",
    "stability": "Item Stability",
}


# ============================================================
# LOAD TEST FILES
# ============================================================

all_results = []

for model, pattern in MODEL_FILES.items():

    files = sorted(glob.glob(pattern))

    if not files:
        print(f"WARNING: No files found for {model}")
        continue

    print(f"\n{model}:")
    print(f"Found {len(files)} test files")

    for filepath in files:

        filename = os.path.basename(filepath)

        print(f"  {filename}")

        # ----------------------------------------------------
        # Extract seed
        # ----------------------------------------------------

        try:
            seed = int(
                filename.split("seed_")[1]
                .split(".csv")[0]
            )

        except (IndexError, ValueError):

            raise ValueError(
                f"Could not extract seed from filename: {filename}"
            )

        # ----------------------------------------------------
        # Load CSV
        # ----------------------------------------------------

        df = pd.read_csv(filepath)

        # ----------------------------------------------------
        # Check columns
        # ----------------------------------------------------

        required_columns = [
            "instance",
            "reward",
            "bins",
            "optimal_bins",
            "utilization",
            "packing_density",
            "stability",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            raise ValueError(
                f"{filename} is missing columns: {missing_columns}"
            )

        # ----------------------------------------------------
        # Convert numeric columns
        # ----------------------------------------------------

        numeric_columns = [
            "reward",
            "bins",
            "optimal_bins",
            "utilization",
            "packing_density",
            "stability",
        ]

        for column in numeric_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        # ----------------------------------------------------
        # Remove invalid rows
        # ----------------------------------------------------

        df = df.dropna(
            subset=numeric_columns
        ).copy()

        # Optimal bins must be positive
        df = df[
            (df["optimal_bins"] > 0) &
            (df["bins"] >= 0)
        ].copy()

        if df.empty:

            print(f"WARNING: No valid rows in {filename}")
            continue

        # ----------------------------------------------------
        # Calculate Optimality Gap
        #
        # Gap = max(0, (Bins - Optimal Bins) / Optimal Bins)
        #
        # If bins <= optimal_bins:
        # Gap = 0
        # ----------------------------------------------------

        df["optimality_gap"] = np.maximum(
            0,
            (
                df["bins"] - df["optimal_bins"]
            ) / df["optimal_bins"]
        )

        # ----------------------------------------------------
        # Calculate metrics per seed
        # ----------------------------------------------------

        result = {

            "model": model,

            "seed": seed,

            "num_test_instances": len(df),

            "mean_reward": df["reward"].mean(),

            "std_reward": df["reward"].std(),

            "mean_bins": df["bins"].mean(),

            "mean_optimal_bins": df["optimal_bins"].mean(),

        }

        # ----------------------------------------------------
        # Mean and STD within test instances
        # ----------------------------------------------------

        for metric in METRICS:

            result[f"mean_{metric}"] = (
                df[metric].mean()
            )

            result[f"std_{metric}"] = (
                df[metric].std()
            )

        # ----------------------------------------------------
        # Optimal Solution Rate
        #
        # Gap = 0 means bins <= optimal_bins
        # ----------------------------------------------------

        result["optimal_solution_rate"] = (
            df["optimality_gap"].eq(0).mean()
        )

        all_results.append(result)


# ============================================================
# CHECK RESULTS
# ============================================================

if not all_results:

    raise RuntimeError(
        "No valid test files were found."
    )


# ============================================================
# PER-SEED RESULTS
# ============================================================

per_seed = pd.DataFrame(all_results)

per_seed = (
    per_seed
    .sort_values(["model", "seed"])
    .reset_index(drop=True)
)


print("\n")
print("=" * 120)
print("TEST METRICS PER SEED")
print("=" * 120)

print(
    per_seed.to_string(index=False)
)


per_seed.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_metrics_per_seed.csv"
    ),
    index=False
)


# ============================================================
# MODEL COMPARISON
#
# Mean and STD across seeds
# ============================================================

aggregation = {

    "mean_reward": ("mean_reward", "mean"),

    "reward_between_seed_std": ("mean_reward", "std"),

    "mean_bins": ("mean_bins", "mean"),

    "mean_optimal_bins": ("mean_optimal_bins", "mean"),

    "optimal_solution_rate": (
        "optimal_solution_rate",
        "mean"
    ),

}

# ------------------------------------------------------------
# Aggregate all metrics
# ------------------------------------------------------------

for metric in METRICS:

    aggregation[f"mean_{metric}"] = (
        f"mean_{metric}",
        "mean"
    )

    aggregation[f"{metric}_between_seed_std"] = (
        f"mean_{metric}",
        "std"
    )


model_summary = (
    per_seed
    .groupby("model", sort=False)
    .agg(**aggregation)
    .reset_index()
)


print("\n")
print("=" * 120)
print("TEST MODEL COMPARISON")
print("MEAN ± STD ACROSS SEEDS")
print("=" * 120)

print(
    model_summary.to_string(index=False)
)


model_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_model_comparison.csv"
    ),
    index=False
)


# ============================================================
# FORMATTED SUMMARY
# ============================================================

formatted_summary = []

for _, row in model_summary.iterrows():

    result = {

        "Model": row["model"],

        "Mean Reward":
            f'{row["mean_reward"]:.4f}',

        "Mean Bins":
            f'{row["mean_bins"]:.2f}',

        "Optimal Solution Rate":
            f'{row["optimal_solution_rate"] * 100:.2f}%',

    }

    for metric in METRICS:

        result[DISPLAY_NAMES[metric]] = (
            f'{row[f"mean_{metric}"]:.4f} ± '
            f'{row[f"{metric}_between_seed_std"]:.4f}'
        )

    formatted_summary.append(result)


formatted_summary = pd.DataFrame(
    formatted_summary
)


print("\n")
print("=" * 120)
print("FINAL SUMMARY")
print("=" * 120)

print(
    formatted_summary.to_string(index=False)
)


formatted_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_final_summary.csv"
    ),
    index=False
)


# ============================================================
# GRAPH FUNCTION
#
# Mean metric ± STD across seeds
# ============================================================

def plot_metric(metric, filename):

    mean_column = f"mean_{metric}"

    std_column = f"{metric}_between_seed_std"

    plt.figure(figsize=(8, 6))

    x = np.arange(len(model_summary))

    means = model_summary[mean_column]

    errors = model_summary[std_column].fillna(0)

    plt.bar(
        x,
        means,
        yerr=errors,
        capsize=6
    )

    plt.xticks(
        x,
        model_summary["model"]
    )

    plt.ylabel(DISPLAY_NAMES[metric])

    plt.title(
        f"Test Mean {DISPLAY_NAMES[metric]} ± STD Across Seeds"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )

    plt.show()


# ============================================================
# GRAPH 1
# MEAN VOLUME UTILIZATION ± STD ACROSS SEEDS
# ============================================================

plot_metric(
    "utilization",
    "test_mean_utilization.png"
)


# ============================================================
# GRAPH 2
# MEAN OPTIMALITY GAP ± STD ACROSS SEEDS
# ============================================================

plot_metric(
    "optimality_gap",
    "test_mean_optimality_gap.png"
)


# ============================================================
# GRAPH 3
# MEAN PACKING DENSITY ± STD ACROSS SEEDS
# ============================================================

plot_metric(
    "packing_density",
    "test_mean_packing_density.png"
)


# ============================================================
# GRAPH 4
# MEAN ITEM STABILITY ± STD ACROSS SEEDS
# ============================================================

plot_metric(
    "stability",
    "test_mean_item_stability.png"
)


# ============================================================
# GRAPH 5
# WITHIN-SEED STD OF ALL METRICS
# ============================================================

for metric in METRICS:

    plt.figure(figsize=(10, 6))

    x = np.arange(len(per_seed))

    plt.bar(
        x,
        per_seed[f"std_{metric}"]
    )

    labels = [
        f'{model}\nSeed {seed}'
        for model, seed
        in zip(
            per_seed["model"],
            per_seed["seed"]
        )
    ]

    plt.xticks(
        x,
        labels
    )

    plt.ylabel(
        f"STD {DISPLAY_NAMES[metric]}"
    )

    plt.title(
        f"Test {DISPLAY_NAMES[metric]} STD Within Test Instances per Seed"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    graph_name = (
        "item_stability"
        if metric == "stability"
        else metric
    )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"test_std_{graph_name}_per_seed.png"
        ),
        dpi=300
    )

    plt.show()


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 100)
print("2D TEST ANALYSIS COMPLETED")
print("=" * 100)

print(
    f"Output directory: {OUTPUT_DIR}"
)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):

    print(f"  {filename}")
