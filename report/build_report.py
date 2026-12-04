"""Build report/report.pdf and report/report.docx from the latest training metrics.

Run after training, prediction and score.py:  python -m report.build_report
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from fpdf import FPDF

from src.data import ARTIFACTS_DIR, ROOT, clean_features, flag_rate_outliers, load

OUT = ROOT / "report"
CHART = ROOT / "scorer_results" / "candidate_december.png"
DRIFT_FIG = OUT / "market_vs_rate.png"


def make_drift_figure():
    df = clean_features(load("train_test.csv"))
    df = df[~flag_rate_outliers(df) & (df.equipment == "Dry Van")]
    daily = df.assign(rpm=df.posted_rate / df.distance).groupby("date").agg(
        rpm=("rpm", "median"), mi=("market_index", "mean"))
    weekly = daily.resample("W").mean()

    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=160)
    ax.plot(weekly.index, weekly.rpm, color="#064A56", lw=2, label="Dry Van median $/mile")
    ax.set_ylabel("$/mile")
    ax2 = ax.twinx()
    ax2.plot(weekly.index, weekly.mi, color="#C26A2E", lw=1.6, ls="--", label="market_index")
    ax2.set_ylabel("market_index")
    ax.set_title("Rates follow market_index, plus a slow upward drift (weekly means)", loc="left", fontsize=11)
    for a in (ax, ax2):
        a.spines[["top"]].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.85), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(DRIFT_FIG)
    plt.close(fig)


def content(m):
    mean = {r["model"]: r for r in m["mean"]}
    hyb, lgbm = mean["hybrid (chosen)"], mean["lightgbm_only"]
    u = m["unseen_cities"]
    folds = pd.DataFrame(m["folds"])

    sections = [
        ("1. Summary", [
            "Goal: predict posted_rate for 12,000 loads dated Nov-Dec 2025, using labelled loads from "
            "Jan-Oct 2025. The final model is a two-stage hybrid: a log-linear model that captures "
            "distance, equipment, market_index and a time trend, plus a LightGBM model that learns the "
            "non-linear remainder.",
            f"Out-of-time validation (mean over 3 folds): MAPE {hyb['MAPE']:.2f}%, MAE ${hyb['MAE']:.0f}, "
            f"RMSE ${hyb['RMSE']:.0f}, vs MAPE {lgbm['MAPE']:.2f}% for LightGBM alone.",
        ]),
        ("2. Data quality issues and fixes", [
            f"- Corrupted rates: {m['outliers_removed']} rows ({m['outliers_removed']/m['rows']:.1%}) have a "
            "rate-per-mile 2-5x above or 0.2-0.5x below the median for the same equipment and distance band, "
            "while clean rows sit within about +/-15%. They look like data-entry errors and were removed from training.",
            "- Negative weights (292 rows): their absolute values match the distribution of positive weights, "
            "so this is a sign error. Fixed with abs().",
            "- Missing weight (300 rows): left as NaN; LightGBM handles missing values natively.",
            "- Missing market_index (374 train / 165 validation rows): market_index is a market-wide daily "
            "value (within-day std ~0.025), so gaps were filled with that day's mean.",
            "- Coordinates do not match real geography but are consistent per city, so they were kept as "
            "location features.",
        ]),
        ("3. Train/test split and validation approach", [
            "The labelled data spans Jan-Oct and the target loads are Nov-Dec, so the real task is "
            "forecasting forward in time. A random split would leak future market conditions into "
            "training and overstate accuracy. Instead I used expanding-window, out-of-time folds:",
            "- Fold 1: train Jan-Apr, test May-Jun",
            "- Fold 2: train Jan-Jun, test Jul-Aug",
            "- Fold 3: train Jan-Aug, test Sep-Oct (closest analogue to the real task)",
            "Each test window is 2 months, the same as the real horizon. Outliers are removed from "
            "training; the main scores use clean test labels, and scores on raw labels are reported too.",
            f"Unseen-city check: validation.csv contains 8 cities that never appear in training. To test "
            f"this, I removed 8 random cities from training and scored only loads touching them "
            f"({u['n']:,} loads): MAPE {u['MAPE']:.2f}%, MAE ${u['MAE']:.0f}. This is why the model uses "
            f"coordinates rather than city names.",
        ]),
        ("4. Model choice", [
            "EDA showed that, after controlling for distance and equipment, the daily rate level is "
            f"explained by market_index plus a steady upward drift (~{m['trend_per_year']:.0%}/year). "
            "Tree models cannot extrapolate a trend: in Sep-Oct the market_index falls back to January "
            "levels, so LightGBM alone predicts January-level rates and under-predicts.",
            "The hybrid handles this: a linear model in log space carries the trend and the main effects, "
            "and LightGBM is fitted on the remaining error using time-free features. The log target makes "
            "errors relative, which suits rates that scale with distance.",
            "Limitation: in fold 2 (only Jan-Jun to train on) market_index and time rise together, so "
            "the trend is over-estimated (~18%/yr) and the hybrid underperforms there. With Jan-Aug or "
            "Jan-Oct data the estimate is stable (6.5-8%/yr), and the final model is trained on Jan-Oct. "
            "Holiday seasonality cannot be learned because Nov-Dec are absent from the training data.",
        ]),
        ("5. December prediction chart", [
            "The December input file has only lane, distance, equipment, weight and date. The missing "
            "inputs were filled the same way the model sees them in real data: coordinates from the city "
            "lookup, market_index from that day's market mean in validation.csv (an input, not a label), "
            "and quote_signal set to its median (load-level noise with no daily pattern). The chart shows "
            "the weekly market cycle on top of a slight upward trend, in line with this lane's history "
            "($757-$870 for Dry Van).",
        ]),
    ]
    show = ["rpm_baseline", "loglinear", "lightgbm_only", "hybrid (chosen)", "hybrid on raw labels"]
    table = folds[folds.model.isin(show)].pivot(index="model", columns="fold", values="MAPE").loc[show]
    table["mean"] = table.mean(axis=1)
    return sections, table.round(2)


def build_pdf(sections, table):
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 17)
    pdf.cell(0, 10, "Freight Rate Prediction - Validation Report", new_x="LMARGIN", new_y="NEXT")
    for title, paras in sections:
        pdf.set_font("Helvetica", "B", 12.5)
        pdf.ln(3)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for p in paras:
            pdf.multi_cell(0, 5.2, p, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        if title.startswith("3."):
            _pdf_table(pdf, table)
        if title.startswith("4."):
            pdf.image(str(DRIFT_FIG), w=180)
        if title.startswith("5."):
            pdf.image(str(CHART), w=185)
    pdf.output(str(OUT / "report.pdf"))


def _pdf_table(pdf, table):
    pdf.ln(1)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(0, 6, "MAPE (%) by out-of-time fold (test months)", new_x="LMARGIN", new_y="NEXT")
    cols = ["model"] + list(table.columns)
    widths = [55] + [28] * (len(cols) - 1)
    for c, w in zip(cols, widths):
        pdf.cell(w, 6, str(c), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9.5)
    for name, row in table.iterrows():
        pdf.set_font("Helvetica", "B" if "chosen" in name else "", 9.5)
        pdf.cell(widths[0], 6, name, border=1)
        for v, w in zip(row, widths[1:]):
            pdf.cell(w, 6, f"{v:.2f}", border=1)
        pdf.ln()
    pdf.ln(2)


def build_docx(sections, table):
    doc = Document()
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.add_heading("Freight Rate Prediction - Validation Report", 0)
    for title, paras in sections:
        doc.add_heading(title, 1)
        for p in paras:
            doc.add_paragraph(p[2:], style="List Bullet") if p.startswith("- ") else doc.add_paragraph(p)
        if title.startswith("3."):
            doc.add_paragraph("MAPE (%) by out-of-time fold (test months)").runs[0].bold = True
            t = doc.add_table(rows=1, cols=len(table.columns) + 1, style="Light Grid Accent 1")
            for cell, name in zip(t.rows[0].cells, ["model"] + list(table.columns)):
                cell.text = str(name)
            for name, row in table.iterrows():
                cells = t.add_row().cells
                cells[0].text = name
                for cell, v in zip(cells[1:], row):
                    cell.text = f"{v:.2f}"
        if title.startswith("4."):
            doc.add_picture(str(DRIFT_FIG), width=Inches(6.3))
        if title.startswith("5."):
            doc.add_picture(str(CHART), width=Inches(6.5))
    doc.save(OUT / "report.docx")


def main():
    if not CHART.exists():
        raise SystemExit("Run score.py first to create scorer_results/candidate_december.png")
    metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text())
    make_drift_figure()
    sections, table = content(metrics)
    build_pdf(sections, table)
    build_docx(sections, table)
    print(f"Wrote {OUT / 'report.pdf'} and {OUT / 'report.docx'}")


if __name__ == "__main__":
    main()
