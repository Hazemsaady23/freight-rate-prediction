import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

summ = pd.read_csv("outputs/cv_summary.csv", index_col=0)
fold = pd.read_csv("outputs/cv_by_fold.csv")
eq = pd.read_csv("outputs/cv_by_equipment.csv", index_col=0)
bd = pd.read_csv("outputs/cv_by_distance.csv")
doc = Document()
for s in doc.sections: s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.8)
doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(10.5)
TEAL = RGBColor(0x06, 0x4A, 0x56)

def h(t, lvl=1):
    p = doc.add_heading(t, lvl)
    for r in p.runs: r.font.color.rgb = TEAL
def para(t): return doc.add_paragraph(t)
def bullets(items):
    for i in items: doc.add_paragraph(i, style="List Bullet")
def table(df, widths=None, bold_row=None):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
    for ri, row in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = f"{v:,.2f}" if isinstance(v, float) else str(v)
            if bold_row is not None and ri == bold_row:
                for r in cells[i].paragraphs[0].runs: r.bold = True
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs: r.font.size = Pt(9.5)
    doc.add_paragraph()

t = doc.add_heading("Freight Rate Prediction: Approach Report", 0)
for r in t.runs: r.font.color.rgb = TEAL
para("Machine Learning Engineer assessment. Goal: predict the posted rate (USD) of 12,000 loads in validation.csv "
     "(1 Nov to 31 Dec 2025) and the fixed December chart lane, using 48,000 labeled loads (1 Jan to 31 Oct 2025).")

h("1. What the data looks like")
bullets([
 "Rate per mile falls steeply with distance: about $2.82/mile under 250 miles and $1.94/mile above 2,000 miles. Distance is the main driver. Equipment adds a smaller effect (Dry Van $2.12, Flatbed $2.30, Reefer $2.38 per mile).",
 "The market moves as a slow, shared daily level (day-to-day autocorrelation 0.96). It ranged about 10% from January to June. `market_index` is a date-level signal: it barely changes within a day.",
 "There is a real weekday pattern: Thursday about +1.2% and Sunday about -1.0% against the average. I found no holiday effect (within 0.2%).",
 "`quote_signal` is a noisy per-load signal. It adds a little accuracy but is far weaker than its raw size suggests.",
])

h("2. Data-quality issues and how I handled them")
table(pd.DataFrame([
 ["Negative weights (292 train, 145 validation)", "Sign errors. Used the absolute value and kept a flag."],
 ["Weight stuck at 47,500 (1,204 loads)", "Looks like a cap. Kept a 'capped' flag."],
 ["Missing weight (300) and market_index (374)", "Weight: median by equipment. market_index: that date's average from all rows (features only, no labels). Missing flags kept."],
 ["Extreme rates: 317 above $5/mile, 329 below $1/mile (1.35%)", "Spread evenly across equipment and months, so it looks like random label noise. Not removed. I trained with an L1 loss, which ignores them, and judged models on MAE."],
 ["8 cities in validation never seen in training (12% of loads)", "Handled through coordinates and distance, not city names."],
 ["City coordinates are not real map positions", "Each city has one fixed coordinate, and stated distance is about 1.18 x straight-line distance everywhere, so they are consistent. I used them as given."],
 ["Level shift: market_index averages 1.08 in train, 0.93 in validation", "The validation range sits inside the training range, but the level is lower. This is why the market level is modelled separately."],
], columns=["Issue", "Action"]))

h("3. How I split and validated")
para("Validation is two months in the future of the training data, so a random split would be misleading: it lets the "
     "model see the same market level on both sides. I used a rolling time split. Each fold trains only on months up to m "
     "and tests on the next two months. Four folds: test months Jun-Jul, Jul-Aug, Aug-Sep and Sep-Oct. "
     "This copies the real task. The final model is then trained on all of Jan-Oct.")
para("Metrics: MAE (main), median absolute error, MAPE, RMSE, R-squared and bias. About 1.4% of labels are random extreme "
     "values. They cap RMSE near 630 for every model (about 170 when they are excluded), so RMSE barely separates models. "
     "MAE and median error show the differences.")

h("4. Models compared")
s = summ.reset_index().rename(columns={"model": "Model"})
table(s[["Model", "MAE", "MedAE", "MAPE", "RMSE", "R2", "Bias"]].rename(columns={"MAPE": "MAPE %"}), bold_row=4)
para("Mean over the 4 folds. The final model had the lowest MAE in every fold: 101.5, 106.9, 102.0 and 106.8 against 107 to 186 for the other models.")
bullets([
 "Rate-per-mile baseline: median rate per mile by distance band and equipment. The floor to beat.",
 "Ridge on log rate: smooth and simple, but it misses interactions.",
 "LightGBM on all features (L1 loss, rate per mile): good on lanes, but it ties the market level to the calendar and to market_index. In my tests market_index alone mispredicted the level (January and September have a similar index but very different rates).",
 "Two-stage level model: the lane/load effect and the market level are learned separately, so each can be forecast the right way.",
 "Two-stage plus lane history (final): the same model with two extra features that describe how each lane has priced relative to the static model in the past. A small gain (MAE 105.2 to 104.3), but consistent in all four folds.",
])

h("5. The chosen model")
bullets([
 "Stage 1: a static LightGBM (L1 loss, 600 trees, 3 seeds) predicts rate per mile from distance, straight-line distance, detour ratio, lane coordinates, equipment, weight, weekday, holiday distance and quote_signal. It is trained on rate per mile divided by that day's market level.",
 "Stage 2: the daily market level is estimated from residuals (7-day smoothing). For new dates it is the average of the last 45 training days, plus half of the fitted slope on the change in market_index.",
 "Lane history: for each lane, the shrunk average (k = 5) of the static model's out-of-fold log residuals, plus the number of past loads. Training rows get out-of-fold values, so a row never sees its own label. Unseen lanes get 0.",
 "Prediction = static rate per mile x level x distance.",
 "Why the shrinkage: using the full market_index slope over-reacted. Half the slope gave the lowest and most stable error across folds, with bias close to zero.",
])
h("Error breakdown (final model, all folds)", 2)
e = eq.reset_index().rename(columns={"equipment": "Equipment", "n": "Loads", "MAPE": "MAPE %"})
table(e[["Equipment", "Loads", "MAE", "MAPE %"]])
b = bd.rename(columns={"band": "Distance (miles)", "n": "Loads", "MAPE": "MAPE %"})
order = ["(0, 250]", "(250, 500]", "(500, 1000]", "(1000, 1500]", "(1500, 2000]", "(2000, 5000]"]
b = b.set_index("Distance (miles)").loc[order].reset_index()
table(b[["Distance (miles)", "Loads", "MAE", "MAPE %"]])
para("Error is about 4 to 5% in every distance band and equipment type. Dollar error grows with distance simply because the loads are worth more.")

h("6. Fixed December prediction chart")
doc.add_picture("scorer_results/candidate_december.png", width=Inches(6.4))
bullets([
 "Predictions run from about $824 to $852 (average $838). In January to October the same lane averaged $857 (32 loads at roughly 360 miles).",
 "The weekly cycle is the weekday effect found in the data: higher mid-week, lower at weekends.",
 "The slow rise over the month comes from market_index rising from 0.919 in November to 0.934 in December (taken from validation.csv). No holiday dip is drawn because the data shows none.",
 "quote_signal is not in the chart file, so I used the validation median.",
])

h("7. Risks and honest limits")
bullets([
 "The market level for Nov and Dec cannot be checked. This is the largest uncertainty: a 3% shift in level is a 3% error on every prediction.",
 "The level settings (45 days, half slope) were chosen on the same 4 folds, so the CV numbers are slightly optimistic.",
 "The chart is a single lane. The December curve rests mostly on the weekday effect and the market_index change.",
 "Random label noise sets a floor on any metric that squares errors.",
])
h("8. Reproduce")
para("Code, dependencies and run instructions are in the repository README. Commands: python evaluate.py, "
     "python train_and_predict.py, then python score.py as in the assessment README.")
import datetime
cp = doc.core_properties
cp.author = ""; cp.last_modified_by = ""; cp.comments = ""; cp.title = "Freight Rate Prediction: Approach Report"
cp.created = cp.modified = datetime.datetime.now()
doc.save("report/Freight_Rate_Report.docx")
