from pybaseball import statcast_batter, statcast_pitcher
import pandas as pd


def get_player_statcast(player_id, player_type, start_date, end_date, save_csv=True, label="player"):

    print("Pulling Statcast data...")

    if player_type == "batter":
        df = statcast_batter(
            start_dt=start_date,
            end_dt=end_date,
            player_id=player_id
        )

    elif player_type == "pitcher":
        df = statcast_pitcher(
            start_dt=start_date,
            end_dt=end_date,
            player_id=player_id
        )

    else:
        raise ValueError("player_type must be 'batter' or 'pitcher'")

    print(f"Rows pulled: {len(df)}")

    if save_csv:
        file_name = f"data/raw_{label}_{player_type}_{player_id}_{start_date}_to_{end_date}.csv"
        df.to_csv(file_name, index=False)
        print("Saved raw data:", file_name)

    return df
