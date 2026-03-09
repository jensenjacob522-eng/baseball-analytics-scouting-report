import sys

from src.player_lookup import get_player_id
from src.get_data import get_player_statcast
from src.whiff_analysis import run_whiff_analysis
from src.location_heatmap import run_location_heatmap
from src.sequence_analysis import run_sequence_analysis
from src.expected_outcomes import run_expected_outcomes_model
from src.report_pdf import build_player_pdf_report


MIN_PITCHES_FOR_REPORT = 10


def make_safe_slug(text: str) -> str:
    return text.lower().replace(" ", "_").replace("-", "_").replace("/", "_")


def main():
    if len(sys.argv) < 2:
        print('Usage: python main.py "First Last"')
        return

    player_name = sys.argv[1]
    start_date = "2024-04-01"
    end_date = "2024-09-30"

    player_id = get_player_id(player_name)
    slug = make_safe_slug(player_name)

    print(f"\nUsing player: {player_name} | MLBAM ID: {player_id}\n")

    df = get_player_statcast(
        player_id=player_id,
        player_type="batter",
        start_date=start_date,
        end_date=end_date,
        save_csv=True,
        label=slug
    )

    player_type_used = "batter"

    if len(df) == 0:
        print("No batter rows found. Trying pitcher data instead...\n")
        df = get_player_statcast(
            player_id=player_id,
            player_type="pitcher",
            start_date=start_date,
            end_date=end_date,
            save_csv=True,
            label=slug
        )
        player_type_used = "pitcher"

    if len(df) == 0:
        print("No Statcast data found for that player in this date range.")
        return

    print(f"Data type used: {player_type_used}\n")

    pitch_counts = df["pitch_type"].value_counts(dropna=True)
    pitch_types = [
        pitch for pitch in pitch_counts.index
        if pitch_counts[pitch] >= MIN_PITCHES_FOR_REPORT
    ]

    print("Pitch counts:")
    print(pitch_counts)
    print(f"\nPitch types kept for report (min {MIN_PITCHES_FOR_REPORT} pitches): {pitch_types}")

    print("\n----- RUNNING 3x3 WHIFF ANALYSIS -----\n")
    run_whiff_analysis(
        df=df,
        pitch_filter=None,
        count_filter=None,
        output_prefix=f"{slug}_all_pitches"
    )

    for pitch in pitch_types:
        run_whiff_analysis(
            df=df,
            pitch_filter=pitch,
            count_filter=None,
            output_prefix=f"{slug}_{pitch}"
        )

    print("\n----- RUNNING TRUE LOCATION HEATMAPS -----\n")
    run_location_heatmap(
        df=df,
        pitch_filter=None,
        output_prefix=f"{slug}_location_all"
    )

    for pitch in pitch_types:
        run_location_heatmap(
            df=df,
            pitch_filter=pitch,
            output_prefix=f"{slug}_location_{pitch}"
        )

    print("\n----- RUNNING PITCH SEQUENCE ANALYSIS -----\n")
    run_sequence_analysis(df=df, output_prefix=f"{slug}_sequences")

    print("\n----- RUNNING EXPECTED OUTCOMES MODEL -----\n")
    run_expected_outcomes_model(df=df, output_prefix=f"{slug}_expected_outcomes")

    print("\n----- BUILDING PDF REPORT -----\n")
    build_player_pdf_report(player_name=player_name, slug=slug)

    print("\nProject run complete. Check the data/ and outputs/ folders.\n")


if __name__ == "__main__":
    main()