import pandas as pd
import matplotlib.pyplot as plt
from src.utils import create_count_column, add_whiff_flag


def run_whiff_analysis(df, pitch_filter=None, count_filter=None, output_prefix="whiff"):
    keep_cols = [
        "player_name",
        "pitch_type",
        "description",
        "plate_x",
        "plate_z",
        "zone",
        "balls",
        "strikes",
        "stand",
        "p_throws"
    ]

    df = df[keep_cols].copy()
    df = create_count_column(df)
    df = add_whiff_flag(df)

    print("Starting whiff analysis...")
    print("Initial rows:", len(df))

    if pitch_filter is not None:
        df = df[df["pitch_type"] == pitch_filter].copy()
        print(f"Rows after pitch filter ({pitch_filter}): {len(df)}")

    if count_filter is not None:
        df = df[df["count"] == count_filter].copy()
        print(f"Rows after count filter ({count_filter}): {len(df)}")

    df = df.dropna(subset=["plate_x", "plate_z"]).copy()
    print("Rows after dropping missing locations:", len(df))

    x_bins = [-2.0, -0.7, 0.7, 2.0]
    z_bins = [0.0, 2.0, 3.0, 5.0]

    x_labels = ["Left", "Middle", "Right"]
    z_labels = ["Low", "Middle", "High"]

    df["x_bucket"] = pd.cut(df["plate_x"], bins=x_bins, labels=x_labels)
    df["z_bucket"] = pd.cut(df["plate_z"], bins=z_bins, labels=z_labels)

    zone_summary = (
        df.dropna(subset=["x_bucket", "z_bucket"])
        .groupby(["z_bucket", "x_bucket"], observed=False)
        .agg(
            pitches=("is_whiff", "count"),
            whiffs=("is_whiff", "sum")
        )
        .reset_index()
    )

    zone_summary["whiff_rate"] = zone_summary["whiffs"] / zone_summary["pitches"]

    print(zone_summary)

    csv_name = f"outputs/{output_prefix}_zone_summary.csv"
    zone_summary.to_csv(csv_name, index=False)
    print("Saved:", csv_name)

    heatmap_data = zone_summary.pivot(
        index="z_bucket",
        columns="x_bucket",
        values="whiff_rate"
    )

    heatmap_data = heatmap_data.reindex(index=["High", "Middle", "Low"])

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(heatmap_data, aspect="auto")

    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns)

    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    title = "Whiff Rate Heatmap"
    if pitch_filter is not None:
        title += f" | {pitch_filter}"
    if count_filter is not None:
        title += f" | Count {count_filter}"

    ax.set_title(title)
    ax.set_xlabel("Horizontal Zone")
    ax.set_ylabel("Vertical Zone")

    for i in range(len(heatmap_data.index)):
        for j in range(len(heatmap_data.columns)):
            value = heatmap_data.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center")

    plt.colorbar(im, ax=ax, label="Whiff Rate")
    plt.tight_layout()

    image_name = f"outputs/{output_prefix}_heatmap.png"
    plt.savefig(image_name)
    print("Saved:", image_name)
    plt.close()
