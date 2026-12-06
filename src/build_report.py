"""
Compile the pipeline outputs (summary.json, CSV tables, PNG charts) into a formatted PDF report.

Usage
  python src/build_report.py --out outputs            # after running retail_pipeline.py
  python src/build_report.py --out outputs --run --data data/retail_store_inventory.csv
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, ListFlowable, ListItem)

NAVY = colors.HexColor("#1F4E79")
ACCENT = colors.HexColor("#F18F01")
LIGHT = colors.HexColor("#EEF3F8")
GREY = colors.HexColor("#6C757D")
DATASET_URL = "https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset"

PAGE_W, PAGE_H = A4
MARGIN = 1.8 * cm
CONTENT_W = PAGE_W - 2 * MARGIN


# --------------------------------------------------------------------------------------
# Styles & helpers
# --------------------------------------------------------------------------------------
def styles() -> dict:
    ss = getSampleStyleSheet()
    base = ParagraphStyle("Body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5,
                          spaceAfter=5, textColor=colors.HexColor("#222222"))
    return {
        "title": ParagraphStyle("T", parent=base, fontName="Helvetica-Bold", fontSize=24, leading=29, textColor=NAVY,
                                spaceAfter=6),
        "subtitle": ParagraphStyle("ST", parent=base, fontSize=12, leading=16, textColor=GREY, spaceAfter=14),
        "h1": ParagraphStyle("H1", parent=base, fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=NAVY,
                             spaceBefore=6, spaceAfter=8),
        "h2": ParagraphStyle("H2", parent=base, fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=NAVY,
                             spaceBefore=8, spaceAfter=4),
        "body": base,
        "caption": ParagraphStyle("C", parent=base, fontSize=8, leading=10.5, textColor=GREY, alignment=TA_CENTER,
                                  spaceAfter=10),
        "cell": ParagraphStyle("Cell", parent=base, fontSize=8, leading=10, spaceAfter=0),
        "cellb": ParagraphStyle("CellB", parent=base, fontName="Helvetica-Bold", fontSize=8, leading=10,
                                spaceAfter=0, textColor=colors.white),
        "kpi_v": ParagraphStyle("KV", parent=base, fontName="Helvetica-Bold", fontSize=15, leading=18,
                                textColor=NAVY, alignment=TA_CENTER, spaceAfter=0),
        "kpi_l": ParagraphStyle("KL", parent=base, fontSize=7.5, leading=9.5, textColor=GREY, alignment=TA_CENTER,
                                spaceAfter=0),
        "small": ParagraphStyle("S", parent=base, fontSize=8, leading=10.5, textColor=GREY),
    }


def fig(path: str, caption: str, st: dict, width: float = CONTENT_W) -> KeepTogether:
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    height = width * h / w
    max_h = 11 * cm
    if height > max_h:
        width, height = width * max_h / height, max_h
    return KeepTogether([Image(path, width=width, height=height), Paragraph(caption, st["caption"])])


def table(df: pd.DataFrame, st: dict, col_widths=None, highlight_row: str | None = None,
          index_label: str = "") -> Table:
    header = [Paragraph(index_label, st["cellb"])] + [Paragraph(str(c), st["cellb"]) for c in df.columns]
    rows = [header]
    for idx, r in df.iterrows():
        rows.append([Paragraph(str(idx), st["cell"])] + [Paragraph(str(v), st["cell"]) for v in r.values])
    t = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#D0D7DE")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if highlight_row is not None and highlight_row in list(df.index):
        i = list(df.index).index(highlight_row) + 1
        style += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FDEBD3"))]
    t.setStyle(TableStyle(style))
    return t


def kpi_cards(items: list[tuple[str, str]], st: dict) -> Table:
    cells = [[Paragraph(v, st["kpi_v"]), Paragraph(l, st["kpi_l"])] for v, l in items]
    row = [Table([[c[0]], [c[1]]], colWidths=[CONTENT_W / len(items) - 6]) for c in cells]
    t = Table([row], colWidths=[CONTENT_W / len(items)] * len(items))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0.5, colors.white),
        ("INNERGRID", (0, 0), (-1, -1), 3, colors.white),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def bullets(items: list[str], st: dict) -> ListFlowable:
    return ListFlowable([ListItem(Paragraph(i, st["body"]), leftIndent=10) for i in items],
                        bulletType="bullet", start="\u2022", leftIndent=12, bulletFontSize=8)


def _on_page(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFillColor(NAVY)
        canvas.rect(0, PAGE_H - 0.55 * cm, PAGE_W, 0.55 * cm, stroke=0, fill=1)
        canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
        canvas.drawString(MARGIN, 1.0 * cm, "Retail Store Inventory & Demand Forecasting Report")
        canvas.drawRightString(PAGE_W - MARGIN, 1.0 * cm, f"Page {doc.page}")
    else:
        canvas.setFillColor(NAVY)
        canvas.rect(0, PAGE_H - 1.2 * cm, PAGE_W, 1.2 * cm, stroke=0, fill=1)
        canvas.setFillColor(ACCENT)
        canvas.rect(0, PAGE_H - 1.35 * cm, PAGE_W, 0.15 * cm, stroke=0, fill=1)
    canvas.restoreState()


def fmt_money(x: float) -> str:
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:,.0f}K"
    return f"${x:,.0f}"


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
def build_pdf(out_dir: str = "outputs", filename: str = "Retail_Inventory_Demand_Forecasting_Report.pdf") -> str:
    out = Path(out_dir)
    S = json.loads((out / "summary.json").read_text())
    F = {k: str(out / "figures" / Path(v).name) for k, v in S["figures"].items()}  # relative to out_dir, not cwd
    k, dq, b, cfg, per = S["kpis"], S["data_quality"], S["business_summary"], S["config"], S["periods"]
    acc = pd.read_csv(out / "forecast_accuracy.csv", index_col=0)
    chain = pd.read_csv(out / "chain_forecast_accuracy.csv", index_col=0)
    sim = pd.read_csv(out / "inventory_simulation.csv", index_col=0)
    cat = pd.read_csv(out / "category_summary.csv", index_col=0)
    seg_cat = pd.read_csv(out / "accuracy_by_category.csv", index_col=0)
    outlook = pd.read_csv(out / "chain_outlook.csv", index_col=0)
    st = styles()
    lg, nv = acc.loc["LightGBM"], acc.loc["Naive (t-1)"]
    ma = acc.loc["Moving avg (28d)"]

    story = []
    # ---------------- Cover + executive summary ----------------
    story += [Spacer(1, 1.2 * cm),
              Paragraph("Retail Store Inventory &amp; Demand Forecasting", st["title"]),
              Paragraph(f"Analysis, forecasting models, business evaluation and recommendations "
                        f"&nbsp;|&nbsp; Data {dq['date_min']} to {dq['date_max']} &nbsp;|&nbsp; Generated {date.today():%d %b %Y}",
                        st["subtitle"])]
    story.append(kpi_cards([
        (f"{k['total_units_sold'] / 1e6:.2f}M", "Units sold"),
        (fmt_money(k["total_revenue"]), "Net revenue"),
        (f"{k['days_of_supply']:.1f}", "Days of supply"),
        (f"{lg['WAPE_%']:.1f}%", "LightGBM WAPE"),
        (f"{b['inventory_reduction_vs_naive_%']:.0f}%", f"Less stock vs naive at {b['target_fill_rate_%']:.0f}% fill"),
    ], st))
    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph("Executive summary", st["h1"]))
    story.append(bullets([
        f"<b>Scope.</b> {dq['clean_rows']:,} daily records for {dq['n_stores']} stores x {dq['n_products']} products "
        f"({dq['n_series']} store-product series) over {dq['n_days']} days. The data is complete: no missing values or duplicate keys.",
        f"<b>Demand profile.</b> The chain sells {k['avg_daily_units_chain']:,.0f} units per day with low day-to-day variability "
        f"(CV {k['daily_units_cv']:.1%}), but individual series are very noisy, which limits achievable series-level accuracy.",
        f"<b>Inventory.</b> Stock on hand averages {k['avg_inventory_per_series_day']:.0f} units per series-day vs "
        f"{k['avg_units_sold_per_series_day']:.0f} sold ({k['days_of_supply']:.1f} days of supply); stock-outs occur on "
        f"{k['stockout_rate']:.1%} of series-days.",
        f"<b>Forecasting.</b> A LightGBM global model reaches {lg['WAPE_%']:.1f}% WAPE on the {cfg['test_days']}-day hold-out "
        f"({lg['MAE_skill_vs_naive_%']:.0f}% lower MAE than naive, but level with a 28-day moving average at "
        f"{acc.loc['Moving avg (28d)', 'WAPE_%']:.1f}%"
        + (f" and a constant mean at {acc.loc['Constant (train mean)', 'WAPE_%']:.1f}%" if "Constant (train mean)" in acc.index else "")
        + f"), bias {lg['Bias_%']:+.1f}%. "
        f"At chain level, Holt-Winters reaches {chain.loc['Holt-Winters', 'WAPE_%']:.1f}% WAPE over a 90-day horizon.",
        f"<b>Business value.</b> To reach a {b['target_fill_rate_%']:.0f}% fill rate, LightGBM-driven replenishment needs "
        f"{b['inventory_reduction_vs_naive_%']:.0f}% less inventory than a naive forecast, about "
        f"{fmt_money(b['inventory_value_release_vs_naive'])} of average stock value released, but "
        f"{abs(b['inventory_reduction_vs_status_quo_%']):.0f}% {'more' if b['inventory_reduction_vs_status_quo_%'] < 0 else 'less'} "
        "than the recorded inventory (which co-moves with sales). The safety factor is tuned on the test window, so treat "
        "these as optimistic bounds.",
        "<b>Data caveat.</b> The dataset's own 'Demand Forecast' column matches sales almost exactly "
        f"(WAPE {k['provided_forecast_wape']:.1%}), so it was treated as a leaked reference and never used as an input.",
    ], st))
    story.append(PageBreak())

    # ---------------- 1. Data & cleaning ----------------
    story.append(Paragraph("1. Data and cleaning", st["h1"]))
    story.append(Paragraph(
        f"Source: Kaggle <i>Retail Store Inventory Forecasting Dataset</i> "
        f"(<link href='{DATASET_URL}' color='#1F4E79'>{DATASET_URL}</link>), file retail_store_inventory.csv. Each row is one "
        "store-product-day with inventory, sales, orders, price, discount, weather, holiday/promotion flag, competitor "
        "price and season.", st["body"]))
    story.append(Paragraph("The cleaning pipeline applies the following steps:", st["body"]))
    story.append(bullets([
        "Standardised column names; parsed dates; cast numerics and categoricals.",
        "Validated the (date, store, product) key for duplicates and checked calendar completeness.",
        "Imputation by forward-fill then series median (kept as a safeguard; no gaps were present).",
        "Business-rule checks: non-negative quantities and prices, discount 0-100%, promo flag binary, sales &lt;= inventory.",
        "Outliers flagged per series with the 1.5 x IQR rule (kept, not removed, as demand spikes are real signal).",
        "Derived fields: effective price, net revenue, price gap to competitor, stock-out flag, sell-through, calendar fields.",
    ], st))
    dq_tab = pd.DataFrame({"Value": [
        f"{dq['raw_rows']:,}", f"{dq['clean_rows']:,}", f"{dq['date_min']} to {dq['date_max']}",
        f"{dq['n_stores']} / {dq['n_products']} / {dq['n_series']}", sum(dq["missing_values"].values()) if dq["missing_values"] else 0,
        dq["duplicate_keys"], f"{dq['calendar_completeness']:.0%}", dq["sales_exceed_inventory"],
        f"{dq['outliers_flagged']:,}", f"{dq['series_with_multiple_categories']} of {dq['n_series']}"]},
        index=["Raw rows", "Clean rows", "Date range", "Stores / products / series", "Missing values",
               "Duplicate keys", "Calendar completeness", "Rows with sales > inventory", "Outliers flagged (IQR)",
               "Series whose category label changes"])
    story.append(table(dq_tab, st, col_widths=[7 * cm, 6 * cm], index_label="Check"))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Note: category and region labels vary across days for the same store-product ID, a known quirk of this "
        "synthetic dataset. They are therefore used as row-level attributes, not as fixed product hierarchy.", st["small"]))
    story.append(PageBreak())

    # ---------------- 2. EDA ----------------
    story.append(Paragraph("2. Exploratory data analysis", st["h1"]))
    story.append(Paragraph(
        f"Chain-level demand is stable around {k['avg_daily_units_chain']:,.0f} units per day. The rolling means show mild "
        "drift rather than strong trend, and the STL decomposition shows only a small weekly component.", st["body"]))
    story.append(fig(F["eda_daily_demand"], "Figure 1. Chain-level daily units sold with 7- and 30-day rolling means.", st))
    story.append(fig(F["eda_monthly_category"], "Figure 2. Monthly units sold by category.", st))
    story.append(fig(F["eda_seasonality"], "Figure 3. Weekday and month seasonality (y-axis truncated to show differences).", st))
    story.append(fig(F["eda_stl"], "Figure 4. STL decomposition of chain demand (weekly period).", st, width=CONTENT_W * 0.92))
    story.append(fig(F["eda_distribution"], "Figure 5. Distribution of series-level daily demand and spread by category.", st))
    top = cat.index[0]
    story.append(Paragraph(
        f"{top} is the largest category by revenue ({fmt_money(cat.loc[top, 'revenue'])}). Revenue is spread evenly "
        "across stores and categories, as the heatmap shows.", st["body"]))
    story.append(fig(F["eda_revenue_heatmap"], "Figure 6. Revenue by store and category ($M).", st, width=CONTENT_W * 0.62))
    cat_tab = cat.copy()
    cat_tab["units"] = cat_tab["units"].map("{:,.0f}".format)
    cat_tab["revenue"] = cat_tab["revenue"].map(fmt_money)
    cat_tab["avg_price"] = cat_tab["avg_price"].map("${:,.2f}".format)
    cat_tab["avg_inventory"] = cat_tab["avg_inventory"].map("{:,.0f}".format)
    cat_tab["stockout_rate"] = cat_tab["stockout_rate"].map("{:.2%}".format)
    cat_tab.columns = ["Units", "Revenue", "Avg price", "Avg inventory", "Stock-out rate"]
    story.append(table(cat_tab, st, index_label="Category"))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Demand drivers", st["h2"]))
    story.append(Paragraph(
        f"Promotion days change average units by {k['promo_lift_pct']:+.1f}%, and weather, season, region, discount "
        f"level and price gap to competitors (average {k['avg_price_gap_pct']:+.1f}%) all show differences of only a few "
        "units. The correlation matrix confirms that, apart from inventory level (sales are capped by stock) and the "
        "provided forecast, numeric fields are nearly uncorrelated with sales.", st["body"]))
    story.append(fig(F["eda_drivers"], "Figure 7. Average units sold by holiday/promotion, weather, season and region.", st))
    story.append(fig(F["eda_price_discount"], "Figure 8. Units sold by price gap to competitor and by discount level.", st))
    story.append(fig(F["eda_correlation"], "Figure 9. Correlation matrix of numeric fields.", st, width=CONTENT_W * 0.7))
    story.append(Paragraph("Inventory health", st["h2"]))
    story.append(Paragraph(
        f"Inventory runs at roughly twice daily demand ({k['days_of_supply']:.1f} days of supply, average sell-through "
        f"{k['avg_sell_through']:.0%}). Stock-outs are rare ({k['stockout_rate']:.1%} of series-days) and similar across stores.",
        st["body"]))
    story.append(fig(F["eda_inventory_health"], "Figure 10. Inventory vs demand, and days of supply / stock-out rate by store.", st))

    # ---------------- 3. Methodology ----------------
    story.append(Paragraph("3. Forecasting methodology", st["h1"]))
    story.append(Paragraph(
        f"The task is a one-day-ahead forecast of units sold per store-product. Data is split by time: training until "
        f"{per['val_start']}, validation {per['val_start']} to {per['test_start']} (used to measure forecast-error spread "
        f"for safety stock), and a hold-out test from {per['test_start']} to {per['end']} ({cfg['test_days']} days). "
        "The final model is refit on train + validation before scoring the test window.", st["body"]))
    story.append(bullets([
        "<b>Baselines:</b> naive (yesterday), seasonal naive (same day last week), 28-day moving average, same-weekday 4-week average.",
        f"<b>LightGBM global model</b> trained across all {dq['n_series']} series with {S['n_features']} features: lags "
        "(1, 2, 3, 7, 14, 21, 28 days), rolling means/std (7, 14, 28), EWM, calendar features, planned price, discount, "
        "promotion, competitor price, price gap, weather and categorical IDs.",
        "<b>Holt-Winters</b> (damped additive trend, weekly seasonality) on chain-level demand, evaluated as a true "
        f"90-day multi-step forecast, then refit to give a {cfg['horizon_future_days']}-day outlook.",
        "<b>Leakage control:</b> 'Demand Forecast', 'Inventory Level', 'Units Ordered' and all same-day outcomes are "
        "excluded from features. The provided forecast is reported only as a reference.",
    ], st))
    story.append(Paragraph("Metrics", st["h2"]))
    story.append(Paragraph(
        "MAE and RMSE (units), WAPE = sum|error| / sum(actual), bias = sum(error) / sum(actual) (negative = under-forecast), "
        "sMAPE, and MAE skill versus the naive forecast.", st["body"]))

    # ---------------- 4. Results ----------------
    story.append(Paragraph("4. Forecast accuracy", st["h1"]))
    a = acc.copy().round(2)
    a.columns = ["MAE", "RMSE", "WAPE %", "Bias %", "sMAPE %", "MAE skill vs naive %"]
    story.append(table(a, st, col_widths=[5.6 * cm] + [(CONTENT_W - 5.6 * cm) / 6] * 6,
                       highlight_row="LightGBM", index_label="Model (series level, hold-out)"))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"LightGBM reaches WAPE {lg['WAPE_%']:.1f}% (bias {lg['Bias_%']:+.1f}%), versus {ma['WAPE_%']:.1f}% for the 28-day "
        f"moving average and {nv['WAPE_%']:.1f}% for naive. "
        + (f"A constant forecast equal to the training mean scores {acc.loc['Constant (train mean)', 'WAPE_%']:.1f}%, "
           f"and the training median {acc.loc['Constant (train median)', 'WAPE_%']:.1f}%, so LightGBM is not distinguishable "
           "from a flat level. " if "Constant (train mean)" in acc.index else "")
        + "Beating naive mainly shows that averaging removes noise; the remaining day-to-day variation behaves like "
        "random noise in this synthetic data, so no model can do much better.", st["body"]))
    story.append(fig(F["model_comparison"], "Figure 11. WAPE by model on the hold-out (excluding the leaky provided forecast).", st))
    story.append(fig(F["model_actual_vs_forecast"], "Figure 12. Hold-out actual vs forecast, summed across all series.", st))
    story.append(fig(F["model_example_series"], "Figure 13. Lowest- and highest-volume series in the hold-out.", st))
    story.append(fig(F["model_feature_importance"], "Figure 14. LightGBM feature importance (share of gain).", st, width=CONTENT_W * 0.75))
    story.append(fig(F["model_residuals"], "Figure 15. Residual distribution and forecast vs actual scatter.", st))
    sc = seg_cat.copy()
    sc["units"] = sc["units"].map("{:,.0f}".format); sc = sc.round(2)
    sc.columns = ["Units (hold-out)", "WAPE %", "Bias %"]
    story.append(Paragraph("Accuracy by category", st["h2"]))
    story.append(table(sc, st, col_widths=[5 * cm, 4 * cm, 3 * cm, 3 * cm], index_label="Category"))
    story.append(Paragraph("Chain-level forecast", st["h2"]))
    ch = chain.round(2); ch.columns = ["MAE", "RMSE", "WAPE %", "Bias %", "sMAPE %"]
    story.append(table(ch, st, highlight_row="Holt-Winters", index_label="Model (chain total, 90-day horizon)"))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Holt-Winters ({chain.loc['Holt-Winters', 'WAPE_%']:.1f}% WAPE) is much better than repeating last week "
        f"({chain.loc['Seasonal naive (repeat last week)', 'WAPE_%']:.1f}%) and about level with a flat 28-day mean "
        f"({chain.loc['Flat 28-day mean', 'WAPE_%']:.1f}%), which confirms that aggregate demand is close to stationary. "
        f"The {cfg['horizon_future_days']}-day outlook projects {S['future_outlook_total_units']:,.0f} units "
        f"(about {outlook['forecast'].mean():,.0f} per day).", st["body"]))
    story.append(fig(F["model_chain_holtwinters"], "Figure 16. Chain-level Holt-Winters forecast and forward outlook with 95% band.", st))
    story.append(PageBreak())

    # ---------------- 5. Business evaluation ----------------
    story.append(Paragraph("5. Business evaluation", st["h1"]))
    story.append(Paragraph(
        f"Forecasts are converted into inventory decisions with a daily order-up-to policy: each evening the store orders "
        f"up to tomorrow's forecast plus safety stock (z x per-series forecast-error std from the validation window); "
        f"unmet demand is lost and leftovers carry over. Holding cost is {cfg['holding_rate_annual']:.0%} of unit price per "
        f"year and lost sales cost {cfg['gross_margin']:.0%} gross margin. For a fair comparison, z is tuned per method so "
        f"that every policy reaches the same {b['target_fill_rate_%']:.0f}% fill rate; the better forecast is the one that "
        "needs less stock to do so.", st["body"]))
    sm = sim.copy()
    show = pd.DataFrame({
        "Safety z": sm["z"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}"),
        "Fill rate": sm["fill_rate_%"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1f}%"),
        "Stock-out days": sm["stockout_days_%"].map("{:.1f}%".format),
        "Avg on hand": sm["avg_on_hand_units"].map("{:,.0f}".format),
        "Avg stock value": sm["inventory_value_avg"].map(fmt_money),
        "Holding cost": sm["holding_cost"].map(fmt_money),
        "Lost margin": sm["lost_margin"].map(lambda v: "n/a" if pd.isna(v) else fmt_money(v)),
    }, index=sm.index)
    story.append(table(show, st, col_widths=[4.6 * cm] + [(CONTENT_W - 4.6 * cm) / 7] * 7,
                       highlight_row="LightGBM", index_label=f"Policy ({cfg['test_days']} days)"))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Status quo = inventory recorded in the dataset over the same window. Its fill rate cannot be observed because "
        "recorded sales are capped by available stock (censored demand).", st["small"]))
    story.append(Spacer(1, 6))
    story.append(kpi_cards([
        (f"{b['inventory_reduction_vs_naive_%']:.0f}%", "Less stock vs naive"),
        (fmt_money(b["inventory_value_release_vs_naive"]), "Avg stock value released"),
        (fmt_money(b["holding_cost_saving_vs_naive_test_window"]), f"Holding cost saved ({cfg['test_days']} d)"),
        (f"{b['lgbm_z_at_target']:.2f}", f"Safety z for {b['target_fill_rate_%']:.0f}% fill"),
    ], st))
    story.append(Spacer(1, 8))
    sq_word = "more" if b["inventory_reduction_vs_status_quo_%"] < 0 else "less"
    story.append(Paragraph(
        f"The trade-off curve shows how much service each extra unit of inventory buys: the LightGBM curve sits to the "
        f"left of the naive curve at every service level. The recorded (status-quo) inventory appears leaner "
        f"(a {b['target_fill_rate_%']:.0f}% policy needs {abs(b['inventory_reduction_vs_status_quo_%']):.0f}% {sq_word} stock), "
        f"but it moves with same-day sales (correlation {k['inventory_sales_corr']:.2f}) - in this synthetic data stock "
        "levels were generated with knowledge of demand. The forecast-vs-naive comparison is therefore the more reliable "
        "comparison, but it uses a safety factor tuned on the test window and a naive forecast that carries all of the "
        "noise; savings should be confirmed in a live pilot.", st["body"]))
    story.append(fig(F["biz_policy_comparison"], f"Figure 17. Inventory required to reach a {b['target_fill_rate_%']:.0f}% fill rate, by forecast method.", st))
    story.append(fig(F["biz_tradeoff"], "Figure 18. Fill rate vs average inventory as the safety factor varies.", st, width=CONTENT_W * 0.85))

    # ---------------- 6. Recommendations ----------------
    story.append(Paragraph("6. Recommendations", st["h1"]))
    for i, r in enumerate(S["recommendations"], 1):
        story.append(KeepTogether([Paragraph(f"{i}. {r['title']}", st["h2"]), Paragraph(r["detail"], st["body"])]))
    story.append(Paragraph("Implementation roadmap", st["h2"]))
    road = pd.DataFrame({
        "Actions": [
            "Deploy the pipeline as a daily batch job; publish next-day forecasts and order-up-to levels per store-product.",
            "Pilot forecast-driven replenishment in one store; track fill rate, stock-outs and on-hand inventory weekly.",
            "Set differentiated service levels by category margin; add supplier lead times and MOQs to the policy.",
            "Run promotion and pricing A/B tests; add results and true lost-sales data to the model.",
        ]}, index=["Weeks 1-2", "Weeks 3-6", "Weeks 7-10", "Ongoing"])
    story.append(table(road, st, col_widths=[3 * cm, CONTENT_W - 3 * cm], index_label="Phase"))
    story.append(Paragraph("Limitations", st["h2"]))
    story.append(bullets([
        "The dataset is synthetic; driver effects (promotion, weather, price) are much weaker than in real retail.",
        "Recorded sales are capped by stock, so true demand on stock-out days is under-stated.",
        "Recorded inventory co-moves with same-day sales, so it is an optimistic benchmark rather than a real policy.",
        "The simulation assumes a 1-day lead time, no order minimums and unlimited supplier capacity.",
    ], st))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        f"Generated by retail_pipeline.py and build_report.py. Configuration: test window {cfg['test_days']} days, "
        f"validation {cfg['val_days']} days, fill-rate target {cfg['target_fill_rate']:.0f}%, holding rate "
        f"{cfg['holding_rate_annual']:.0%}/yr, gross margin {cfg['gross_margin']:.0%}. Dataset: "
        f"<link href='{DATASET_URL}' color='#1F4E79'>{DATASET_URL}</link>", st["small"]))

    path = out / filename
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="Retail Store Inventory & Demand Forecasting Report", author="Retail Analytics")
    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the PDF report from pipeline outputs")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--run", action="store_true", help="Run the full pipeline first")
    ap.add_argument("--data", default="data/retail_store_inventory.csv")
    args = ap.parse_args()
    if args.run:
        from retail_pipeline import Config, run_pipeline
        run_pipeline(Config(data_path=args.data, out_dir=args.out))
    print("PDF report:", build_pdf(args.out))


if __name__ == "__main__":
    main()
