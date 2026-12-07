# Loom script (2 to 3 minutes, camera on)

Read it naturally; do not memorize it. About 380 words is roughly 2.5 minutes. Screen to show is in [brackets].

**0:00 Intro (10 s)**
"Hi, I'm [your name]. This is my freight rate prediction solution. I'll cover what I found in the data, the data problems, why I chose this model, how I validated it, and the main code."

**0:10 Key findings (30 s)** [show outputs or a quick plot]
"Three things matter. One: distance drives the rate. Rate per mile falls from about 2.80 dollars under 250 miles to 1.90 above 2,000 miles. Two: the market moves as a slow shared level over time, about 10 percent between January and June. Three: there's a real weekday pattern, about plus 1 percent on Thursdays and minus 1 percent on Sundays. I found no holiday effect."

**0:40 Data-quality issues (30 s)** [show the table in the report, section 2]
"Negative weights, which were sign errors, so I used absolute values. Some missing weights and market index values, filled by equipment median and by that day's average. About 1.4 percent of rates are extreme, above 5 or below 1 dollar a mile, spread evenly, so it looks like random label noise. I didn't delete them, I used a loss that ignores them. And 8 cities in validation never appear in training, so I rely on coordinates and distance."

**1:10 Training and validation (30 s)** [show evaluate.py or the fold table]
"Validation is two months in the future, so I used a rolling time split: train up to month m, test the next two months, four times. A random split would leak the market level and look better than it is. I judged models mainly on MAE, because the random extreme values stop RMSE from telling models apart."

**1:40 Model choice (30 s)** [show results table]
"I compared five models. A rate-per-mile baseline, ridge, one LightGBM on everything, a two-stage model, and the final one, which adds lane history. The two-stage idea separates the lane and load effect from the market level, so each is handled properly. Lane history adds how each lane priced in the past. MAE was 104 dollars against 149 for the baseline and 136 for the plain LightGBM, and it won every fold."

**2:10 Code walkthrough (30 s)** [show src/level_model.py, then train_and_predict.py]
"In level_model.py, daily_level estimates the market level from residuals. the LevelModel class trains the static model on level-adjusted rate per mile, forecasts the level from the last 45 days plus half the market index slope, and multiplies back by distance. It also builds the lane history features. train_and_predict.py trains on all data and writes the validation file and the December chart."

**2:40 Close (10 s)** [show December chart]
"The December chart shows the weekly cycle. The biggest risk is the November and December market level, which I can't check. Thanks for watching."
