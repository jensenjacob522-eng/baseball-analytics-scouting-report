import numpy as np
import matplotlib.pyplot as plt


def run_location_heatmap(df, pitch_filter=None, output_prefix="location_heatmap"):
    keep_cols = ["plate_x", "plate_z", "pitch_type", "description"]
    df = df[keep_cols].copy()
    df = df.dropna(subset=["plate_x", "plate_z"])

    if pitch_filter is not None:
        df = df[df["pitch_type"] == pitch_filter].copy()

    whiff_descriptions = ["swinging_strike", "swinging_strike_blocked"]
    df["is_whiff"] = df["description"].isin(whiff_descriptions).astype(int)

    if len(df) == 0:
        print(f"No data for heatmap: {output_prefix}")
        return

    x_edges = np.linspace(-2.0, 2.0, 41)
    z_edges = np.linspace(0.0, 5.0, 41)

    all_hist, _, _ = np.histogram2d(
        df["plate_x"],
        df["plate_z"],
        bins=[x_edges, z_edges]
    )

    whiff_hist, _, _ = np.histogram2d(
        df.loc[df["is_whiff"] == 1, "plate_x"],
        df.loc[df["is_whiff"] == 1, "plate_z"],
        bins=[x_edges, z_edges]
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        whiff_rate = np.divide(
            whiff_hist,
            all_hist,
            out=np.zeros_like(whiff_hist, dtype=float),
            where=all_hist > 0
        )

    heatmap = whiff_rate.T

    fig, ax = plt.subplots(figsize=(7, 7))

    im = ax.imshow(
        heatmap,
        origin="lower",
        extent=[x_edges[0], x_edges[-1], z_edges[0], z_edges[-1]],
        aspect="auto"
    )

    # strike zone box
    left, right = -0.83, 0.83
    bottom, top = 1.5, 3.5

    ax.plot([left, right], [top, top], linewidth=2)
    ax.plot([left, right], [bottom, bottom], linewidth=2)
    ax.plot([left, left], [bottom, top], linewidth=2)
    ax.plot([right, right], [bottom, top], linewidth=2)

    ax.set_xlabel("plate_x")
    ax.set_ylabel("plate_z")

    title = "Whiff Location Heatmap"
    if pitch_filter is not None:
        title += f" | {pitch_filter}"
    ax.set_title(title)

    plt.colorbar(im, ax=ax, label="Whiff Rate")
    plt.tight_layout()

    file_name = f"outputs/{output_prefix}.png"
    plt.savefig(file_name)
    print("Saved:", file_name)

    plt.close()
