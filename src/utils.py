import pandas as pd


def create_count_column(df):
    df = df.copy()
    df["count"] = df["balls"].astype(str) + "-" + df["strikes"].astype(str)
    return df


def add_whiff_flag(df):
    df = df.copy()
    whiff_descriptions = ["swinging_strike", "swinging_strike_blocked"]
    df["is_whiff"] = df["description"].isin(whiff_descriptions).astype(int)
    return df
