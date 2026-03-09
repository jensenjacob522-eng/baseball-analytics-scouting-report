import pandas as pd


def run_sequence_analysis(df, output_prefix="sequence"):

    needed_cols = [
        "game_date",
        "at_bat_number",
        "pitch_number",
        "pitch_type"
    ]

    df = df[needed_cols].copy()

    df = df.sort_values(["game_date","at_bat_number","pitch_number"])

    df["prev_pitch"] = df.groupby(
        ["game_date","at_bat_number"]
    )["pitch_type"].shift(1)

    sequence_summary = (
        df.dropna()
        .groupby(["prev_pitch","pitch_type"])
        .size()
        .reset_index(name="count")
        .sort_values("count",ascending=False)
    )

    print("Top pitch sequences:")
    print(sequence_summary.head(20))

    file_name = f"outputs/{output_prefix}.csv"
    sequence_summary.to_csv(file_name,index=False)

    print("Saved:", file_name)
