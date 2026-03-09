from pybaseball import playerid_lookup


def get_player_id(full_name):
    parts = full_name.split()

    if len(parts) < 2:
        raise ValueError("Use full name like 'Aaron Judge'")

    first = parts[0]
    last = parts[-1]

    results = playerid_lookup(last, first)

    if results.empty:
        raise ValueError(f"No player found for {full_name}")

    player_id = int(results.iloc[0]["key_mlbam"])

    print("\nPlayer lookup results:")
    print(results[["name_first", "name_last", "key_mlbam"]].head())

    return player_id
