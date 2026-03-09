import os
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    PageBreak
)


def _safe_read_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def _safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _clean_display_df(df, max_rows=12):
    if df is None or df.empty:
        return None

    df = df.head(max_rows).copy()
    df = df.replace([float("inf"), float("-inf")], pd.NA)
    df = df.where(pd.notna(df), "")

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].apply(
                lambda x: "" if x == "" else round(float(x), 3)
            )

    return df


def _styled_table_from_df(df, max_rows=12, font_size=9):
    df = _clean_display_df(df, max_rows=max_rows)

    if df is None or df.empty:
        return Paragraph("No data available.", getSampleStyleSheet()["BodyText"])

    data = [list(df.columns)] + df.astype(str).values.tolist()

    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#EAF0F6")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _add_image_if_exists(story, path, width=5.8 * inch, height=4.1 * inch):
    if os.path.exists(path):
        story.append(Image(path, width=width, height=height))
        story.append(Spacer(1, 0.12 * inch))


def _pretty_pitch_label(pitch_code):
    mapping = {
        "FF": "Four-Seam Fastball",
        "SI": "Sinker",
        "FC": "Cutter",
        "SL": "Slider",
        "CH": "Changeup",
        "CU": "Curveball",
        "KC": "Knuckle Curve",
        "FS": "Splitter",
        "ST": "Sweeper",
        "SV": "Slurve",
        "CS": "Slow Curve",
        "KN": "Knuckleball",
        "EP": "Eephus",
        "FO": "Forkball",
        "SC": "Screwball",
        "FA": "Fastball"
    }
    return mapping.get(pitch_code, pitch_code)


def _find_pitch_codes(slug):
    pitch_codes = set()

    if not os.path.exists("outputs"):
        return []

    for filename in os.listdir("outputs"):
        if not filename.startswith(f"{slug}_"):
            continue

        if filename.endswith("_zone_summary.csv"):
            base = filename.replace(f"{slug}_", "").replace("_zone_summary.csv", "")
            if base != "all_pitches":
                pitch_codes.add(base)

    return sorted(pitch_codes)


def _generate_scouting_summary(slug):
    notes = []

    all_zone = _safe_read_csv(f"outputs/{slug}_all_pitches_zone_summary.csv")
    expected_summary = _safe_read_csv(f"outputs/{slug}_expected_outcomes_summary.csv")
    seq_df = _safe_read_csv(f"outputs/{slug}_sequences.csv")
    pitch_codes = _find_pitch_codes(slug)

    if all_zone is not None and not all_zone.empty:
        zone_df = all_zone.copy()
        zone_df["whiff_rate"] = pd.to_numeric(zone_df["whiff_rate"], errors="coerce")
        zone_df["pitches"] = pd.to_numeric(zone_df["pitches"], errors="coerce")
        zone_df = zone_df[zone_df["pitches"] >= 5].copy()

        if not zone_df.empty:
            top_zone = zone_df.sort_values("whiff_rate", ascending=False).iloc[0]
            notes.append(
                f"Highest overall whiff vulnerability showed up {str(top_zone['z_bucket']).lower()}-"
                f"{str(top_zone['x_bucket']).lower()}, where whiff rate reached "
                f"{_safe_float(top_zone['whiff_rate']):.3f} across {int(_safe_float(top_zone['pitches']))} pitches."
            )

    best_pitch_note = None
    best_pitch_rate = -1

    for pitch_code in pitch_codes:
        pitch_zone = _safe_read_csv(f"outputs/{slug}_{pitch_code}_zone_summary.csv")
        if pitch_zone is None or pitch_zone.empty:
            continue

        pitch_df = pitch_zone.copy()
        pitch_df["whiff_rate"] = pd.to_numeric(pitch_df["whiff_rate"], errors="coerce")
        pitch_df["pitches"] = pd.to_numeric(pitch_df["pitches"], errors="coerce")
        pitch_df = pitch_df[pitch_df["pitches"] >= 5].copy()

        if pitch_df.empty:
            continue

        row = pitch_df.sort_values("whiff_rate", ascending=False).iloc[0]
        rate = _safe_float(row["whiff_rate"])

        if rate > best_pitch_rate:
            best_pitch_rate = rate
            best_pitch_note = (
                f"{_pretty_pitch_label(pitch_code)} ({pitch_code}) created the biggest swing-and-miss threat, "
                f"peaking {str(row['z_bucket']).lower()}-{str(row['x_bucket']).lower()} at {rate:.3f}."
            )

    if best_pitch_note:
        notes.append(best_pitch_note)

    if seq_df is not None and not seq_df.empty:
        seq = seq_df.iloc[0]
        notes.append(
            f"The most common pitch-to-pitch pattern was {seq['prev_pitch']} → {seq['pitch_type']} "
            f"({int(_safe_float(seq['count']))} times), suggesting a repeatable attack sequence."
        )

    if expected_summary is not None and not expected_summary.empty:
        metric_map = dict(zip(expected_summary["metric"], expected_summary["value"]))
        avg_xba = _safe_float(metric_map.get("avg_xBA", 0))
        avg_xslg = _safe_float(metric_map.get("avg_xSLG", 0))
        avg_xwoba = _safe_float(metric_map.get("avg_xwOBA_est", 0))

        notes.append(
            f"Expected outcomes estimated an average xBA of {avg_xba:.3f}, "
            f"xSLG of {avg_xslg:.3f}, and xwOBA of {avg_xwoba:.3f} on tracked batted-ball events."
        )

    if not notes:
        notes.append("No scouting summary was available from the current output files.")

    return notes[:4]


def _contact_quality_profile(slug):
    preds = _safe_read_csv(f"outputs/{slug}_expected_outcomes_predictions.csv")

    if preds is None or preds.empty:
        return None, None

    for col in ["launch_speed", "launch_angle", "hard_hit", "xBA", "xSLG", "xwOBA_est"]:
        if col in preds.columns:
            preds[col] = pd.to_numeric(preds[col], errors="coerce")

    hard_hit_rate = preds["hard_hit"].mean() if "hard_hit" in preds.columns else None

    contact_summary = pd.DataFrame({
        "metric": [
            "Batted Balls",
            "Average Exit Velocity",
            "Average Launch Angle",
            "Hard Hit Rate"
        ],
        "value": [
            len(preds),
            preds["launch_speed"].mean() if "launch_speed" in preds.columns else None,
            preds["launch_angle"].mean() if "launch_angle" in preds.columns else None,
            hard_hit_rate
        ]
    })

    expected_prod = pd.DataFrame({
        "metric": [
            "Expected Batting Average (xBA)",
            "Expected Slugging (xSLG)",
            "Expected wOBA"
        ],
        "value": [
            preds["xBA"].mean() if "xBA" in preds.columns else None,
            preds["xSLG"].mean() if "xSLG" in preds.columns else None,
            preds["xwOBA_est"].mean() if "xwOBA_est" in preds.columns else None
        ]
    })

    return contact_summary, expected_prod


def _add_pitch_section(story, slug, pitch_code, heading_style):
    pitch_label = _pretty_pitch_label(pitch_code)
    pitch_zone = _safe_read_csv(f"outputs/{slug}_{pitch_code}_zone_summary.csv")

    story.append(Paragraph(f"{pitch_label} ({pitch_code}) - Zone Summary", heading_style))
    story.append(_styled_table_from_df(pitch_zone, max_rows=9, font_size=8))
    story.append(Spacer(1, 0.10 * inch))
    _add_image_if_exists(story, f"outputs/{slug}_{pitch_code}_heatmap.png")


def _add_location_section(story, slug, pitch_code, heading_style):
    pitch_label = _pretty_pitch_label(pitch_code)
    story.append(Paragraph(f"{pitch_label} ({pitch_code}) - True Location Heatmap", heading_style))
    _add_image_if_exists(story, f"outputs/{slug}_location_{pitch_code}.png")


def build_player_pdf_report(player_name, slug):
    output_pdf = f"outputs/{slug}_report_clean.pdf"

    doc = SimpleDocTemplate(
        output_pdf,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=colors.HexColor("#163A5F"),
        spaceAfter=10
    )
    heading_style = ParagraphStyle(
        "HeadingStyle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        textColor=colors.HexColor("#163A5F"),
        spaceBefore=8,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
        spaceAfter=4
    )

    story = []

    story.append(Paragraph(f"{player_name} - Baseball Analytics Report", title_style))
    story.append(Paragraph(
        "Automated player report including swing-and-miss vulnerability, true pitch-location heatmaps, pitch sequencing, and expected outcomes modeling.",
        body_style
    ))
    story.append(Spacer(1, 0.12 * inch))

    scouting_notes = _generate_scouting_summary(slug)
    story.append(Paragraph("Scouting Summary", heading_style))
    for note in scouting_notes:
        story.append(Paragraph(f"• {note}", body_style))
    story.append(Spacer(1, 0.12 * inch))

    story.append(Paragraph("Swing & Miss Patterns", heading_style))
    story.append(Paragraph(
        "These visuals summarize whiff tendencies using both 3x3 zone grids and true plate-location heatmaps.",
        body_style
    ))

    all_zone = _safe_read_csv(f"outputs/{slug}_all_pitches_zone_summary.csv")
    story.append(Paragraph("All Pitches - Zone Summary", heading_style))
    story.append(_styled_table_from_df(all_zone, max_rows=9, font_size=8))
    story.append(Spacer(1, 0.10 * inch))
    _add_image_if_exists(story, f"outputs/{slug}_all_pitches_heatmap.png")

    pitch_codes = _find_pitch_codes(slug)
    for pitch_code in pitch_codes:
        _add_pitch_section(story, slug, pitch_code, heading_style)

    story.append(PageBreak())

    story.append(Paragraph("True Location Heatmaps", heading_style))
    story.append(Paragraph(
        "These heatmaps use actual plate_x and plate_z coordinates rather than broad 3x3 zone bins.",
        body_style
    ))

    story.append(Paragraph("All Pitches - True Location Heatmap", heading_style))
    _add_image_if_exists(story, f"outputs/{slug}_location_all.png")

    for pitch_code in pitch_codes:
        _add_location_section(story, slug, pitch_code, heading_style)

    story.append(PageBreak())

    story.append(Paragraph("Pitch Mix Sequencing", heading_style))
    story.append(Paragraph(
        "Most common pitch-to-pitch transitions faced by the hitter.",
        body_style
    ))

    seq_df = _safe_read_csv(f"outputs/{slug}_sequences.csv")
    story.append(Paragraph("Top Overall Pitch Sequences", heading_style))
    story.append(_styled_table_from_df(seq_df, max_rows=15, font_size=8))

    story.append(PageBreak())

    story.append(Paragraph("Expected Outcomes Model", heading_style))
    story.append(Paragraph(
        "Model outputs estimate expected batting average, expected slugging, and estimated expected wOBA based on contact quality.",
        body_style
    ))

    expected_summary = _safe_read_csv(f"outputs/{slug}_expected_outcomes_summary.csv")
    story.append(Paragraph("Model Summary", heading_style))
    story.append(_styled_table_from_df(expected_summary, max_rows=10, font_size=8))
    story.append(Spacer(1, 0.10 * inch))

    contact_summary, expected_prod = _contact_quality_profile(slug)

    story.append(Paragraph("Contact Quality Profile", heading_style))
    story.append(_styled_table_from_df(contact_summary, max_rows=10, font_size=8))
    story.append(Spacer(1, 0.12 * inch))

    story.append(Paragraph("Expected Production", heading_style))
    story.append(_styled_table_from_df(expected_prod, max_rows=10, font_size=8))

    doc.build(story)
    print("Saved:", output_pdf)
