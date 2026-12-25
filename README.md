<div align="center">

# Store Sales Forecasting: Paydays, Holidays and the Next 16 Days

**How much do paydays and holidays really lift supermarket sales, and can a model beat "same as last week"? Five models, leakage-safe features and a Streamlit demo.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-EB5E28)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2E7D32)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-FFCC00)
![Prophet](https://img.shields.io/badge/Prophet-1.6-3B5998)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)

<img src="reports/figures/readme_forecast.png" alt="Actual sales, combined model forecast and repeat-last-week baseline on the 16-day test window" width="90%">

</div>

---

## Highlights

- **35% less volume error than "repeat last week"** on a 16-day test window (WAPE 13.4% vs. 20.7%), and 24% less than a stronger 4-week weekday average.
- **Paydays lift total sales by about 8%** for three days, peaking at **+17% the day after payday**, not on payday itself.
- **Not every holiday triggers a shopping rush:** sales rise 11% *on* national holidays and 22% before Christmas, but fall about 4% in the three days before an ordinary holiday.
- **Five models compared** on four time-ordered validation windows. The final forecast averages the best of them with two models that look at the problem differently.
- **Hand-built features mattered more than model complexity:** plain Ridge regression beat Prophet.
- **Three data traps found and fixed**, including one that made the model predict holiday sales about 80% too low ([details](#5-what-nearly-went-wrong)).

---

## 1. Problem

In Indonesia, shopping surges before Eid and after the holiday bonus is paid. A store that misjudges the surge loses twice: empty shelves during the rush, unsold stock after it. That was the inspiration for this project. The data comes from **Corporación Favorita, a supermarket chain in Ecuador**, so every number below describes Ecuador, not Indonesia.

Three questions:

1. Do sales rise around holidays and paydays, and by how much?
2. Which product categories react the most, and which do not?
3. How accurately can the next 16 days be forecast, compared with a naive guess?

## 2. Data

[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) (Kaggle): 3,000,888 daily records, 54 stores, 33 product families, January 2013 to August 2017, plus holidays, promotions, transactions and oil prices. The data is **not** included in this repository.

## 3. How much do paydays and holidays matter?

Raw averages are misleading because holidays can fall on weekends or during promotions. The effects are therefore estimated with a regression that controls for weekday, month, promotions, special events and the April 2016 earthquake.

| Period | Effect on total sales | 95% confidence interval |
|---|---|---|
| Payday (15th and month end, day 0 to +2) | **+8.3%** | +6.6% to +10.0% |
| National holiday | **+11.1%** | +6.7% to +15.8% |
| Before Christmas (14-24 Dec) | **+21.7%** | +13.8% to +30.2% |
| Three days before an ordinary national holiday | **-4.4%** | -6.7% to -2.1% |

<p align="center"><img src="reports/figures/readme_payday.png" alt="Sales by days since payday, peaking one day after payday" width="75%"></p>

The most affected product families (only effects that remain significant after correcting for testing 33 families):

<p align="center"><img src="reports/figures/readme_families.png" alt="Top product families for payday, holiday and pre-Christmas effects" width="100%"></p>

Books, magazines, frozen foods and alcohol are among the seven families with no reliable payday effect.

## 4. Forecasting results

```
Sales, promotions, holidays, transactions, oil price
        │
        ▼
81 features, computed only from days BEFORE the forecast starts
(+ calendar and promotion plan, which are known in advance)
        │
        ▼
Training on the last 12 months; the weight of older data halves every 120 days
        │
        ▼
5 models, 1 combined model and 2 baselines on 4 validation windows of 16 days (28 May - 30 Jul 2017)
        │
        ▼
Combined model selected ─► final test on 31 Jul - 15 Aug 2017
```

| Model | Validation RMSLE | Test RMSLE | Test WAPE | Test bias |
|---|---|---|---|---|
| **Combined model (selected)** | **0.3756** | **0.3881** | **13.4%** | +2.9% |
| XGBoost per category | 0.3788 | 0.3891 | 13.2% | +1.7% |
| Recursive LightGBM | 0.3799 | 0.3963 | 14.8% | +5.9% |
| LightGBM | 0.3802 | 0.3970 | 14.0% | +1.6% |
| XGBoost | 0.3808 | 0.4027 | 13.9% | +1.2% |
| CatBoost | 0.3907 | 0.3939 | 14.0% | +1.8% |
| Ridge regression | 0.4114 | 0.4709 | 17.7% | -3.6% |
| Prophet | 0.4404 | 0.4964 | 16.1% | -1.6% |
| Baseline: 4-week weekday average | 0.4517 | 0.5311 | 17.6% | +0.6% |
| Baseline: repeat last week | 0.5230 | 0.6170 | 20.7% | +0.4% |

*RMSLE* measures relative error, so small and large categories both count. *WAPE* is total absolute error divided by total sales.

The **combined model** is the average of three forecasts, each made in a different way:

- **LightGBM:** one model for all categories that forecasts the 16 days at once.
- **XGBoost per category:** 33 small models, one per product category, with 29 extra features such as sales of the same category in similar stores. Two of these ideas (similar stores, and promotions on other categories in the same store) come from a [public Kaggle notebook by rouaanaim](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts).
- **Recursive LightGBM:** it only learns to forecast tomorrow. That forecast is then treated as history to forecast the day after, 16 times in a row.

Their errors fall in different places and partly cancel out, so the average beats each of the three in all four validation windows (RMSLE 0.3756 vs. 0.3788 for the best single one). A neural network was also tried; adding it lowered RMSLE by less than 0.001, so it was left out.

### Three versions

| Version | Selected model | Validation RMSLE | Test RMSLE | Test WAPE | What changed |
|---|---|---|---|---|---|
| 1 | XGBoost | 0.3888 | 0.4119 | 13.7% | Starting point |
| 2 | Average of two XGBoost models | 0.3785 | 0.3910 | 13.2% | Training data up to the last days before the forecast, more weight on recent days, features on past paydays, daily lags and promotion changes |
| 3 | Combined model | 0.3756 | 0.3881 | 13.4% | 29 extra features for the per-category models, plus the recursive model |

Version 3 lowered RMSLE again, but its WAPE is slightly higher than version 2's: the recursive model over-forecast this test window by 5.9%. The selection was not changed after seeing this.

**The test window was opened three times**, once per version. Every choice was made on validation data, but the idea of working on paydays came partly from the first test, so the final result may be slightly optimistic. Earlier results are kept in [`holdout_scores_first_version.csv`](reports/tables/holdout_scores_first_version.csv) and [`holdout_scores_second_version.csv`](reports/tables/holdout_scores_second_version.csv).

### How much lower could the error go?

Daily sales of one category in one store are partly random. As a thought experiment, the test forecast was corrected with the *true* average of every category per day, every store per day and every store-category pair: 3,174 numbers that no forecast could know. RMSLE still only falls from 0.39 to 0.33. What remains is the day-to-day variation of single store-category pairs, which this data barely explains.

### Other findings

- The model beats the 4-week average in **32 of 33** product families. The largest are also among the most accurate: Grocery I (30% of sales) 10.4% WAPE, Produce (15%) 8.4%.
- Error grows only slightly with distance: about 0.38 RMSLE in the first week and 0.40 in the last days.
- **Promotions are the most useful extra information.** Oil price adds almost nothing over a 16-day horizon.

## 5. What nearly went wrong

**1. "Holiday" learned as "closed".** New Year's Day is a national holiday on which almost every store is closed. Trained on it, the model concluded that holidays mean near-zero sales and forecast the November 2016 holidays about 80% too low. The four validation windows contained no national holiday, so they could not reveal it; an extra test on five holiday windows did. The fix was made before the test window was opened, and holiday features now help in all five holiday windows.

**2. Growth that was not growth.** Several families, such as Produce, were barely recorded until mid-2015 and then jumped a thousandfold. Prophet read this as a yearly pattern and forecast Produce almost 8 times too high. Each family now starts when its recording becomes stable.

**3. A fake pre-holiday alcohol boom.** Alcohol sales are zero in every store on almost every Sunday until May 2016, so the product was evidently not on sale. Without excluding those days, the pre-holiday effect for alcohol looked like +95%; the corrected estimate is +28%.

Leakage is also tested directly: replacing all future sales, transactions and oil prices with nonsense must leave every feature unchanged ([`tests/test_pipeline.py`](tests/test_pipeline.py)).

## 6. Limitations

- One 16-day test window in August, opened three times (see section 4). Accuracy in December may differ.
- **The model still underestimates paydays:** forecasts were 6-8% too low from 31 July to 2 August, and 13-16% too high on the weekend after the 11 August holiday.
- Promotion plans are assumed to be known 16 days ahead.
- Rarely sold families (books, home appliances, baby care) are not forecast reliably at daily level.
- The effects are associations after adjustment, not proof of cause. They should not be transferred to Indonesia without local data.

## 7. Project structure

```
├── notebooks/            # 00 problem definition → 01 EDA → 02 effects → 03 baseline → 04 modeling → 05 evaluation
├── src/                  # Reusable code called by the notebooks and the app
│   ├── data.py               # Loading, sales panel, recording checks
│   ├── calendar_features.py  # Holidays (including transferred ones) and paydays
│   ├── features.py           # Leakage-safe features and training sets
│   ├── extended_features.py  # Extra features for the per-category models
│   ├── windows.py            # Rolling and group averages shared by the feature code
│   ├── effects.py            # Payday and holiday effect estimates
│   ├── plots.py
│   └── modeling/             # Baselines, five models, recursive and combined model, metrics, experiments
├── streamlit_app/        # Interactive demo
├── scripts/              # Rerun experiments, build demo data, README figures and a Kaggle submission file
├── tests/                # Leakage, calendar, metric and model tests on synthetic data
├── reports/              # Figures and result tables
├── docs/                 # Project story (Indonesian)
└── data/                 # Kaggle files go into data/raw/ (not versioned)
```

## 8. How to run

```bash
conda create -n store-sales python=3.11
conda activate store-sales
pip install -r requirements.txt
pip install -r requirements-gpu.txt   # optional, NVIDIA GPU only
```

1. Join the competition on Kaggle, download the data and extract the CSV files into `data/raw/`.
2. Run the notebooks in order, from `01_eda.ipynb` to `05_evaluation.ipynb`.
3. Build the demo data and start the app:

```bash
python scripts/build_app_data.py
streamlit run streamlit_app/app.py
```

To rerun every experiment: `python scripts/run_experiments.py`. Ridge, LightGBM, XGBoost and CatBoost use an NVIDIA GPU automatically when one is available and fall back to the CPU otherwise (Prophet is CPU only). Set `STORE_SALES_DEVICE=cpu` to force the CPU. In an early comparison on an RTX 3060, CatBoost training dropped from about 300 to 29 seconds per validation window.

## 9. Tech stack

Python · pandas · statsmodels · Prophet · scikit-learn · LightGBM · XGBoost · CatBoost · CuPy · SHAP values · Streamlit · Plotly · pytest · GitHub Actions

## Author

**Daffa Nayottama**
[LinkedIn](https://www.linkedin.com/in/daffanayottama/) · [GitHub](https://github.com/ddapppa)
