<div align="center">

# Store Sales Forecasting: Paydays, Holidays and the Next 16 Days

**How much do paydays and holidays really lift supermarket sales, and can a model beat "same as last week"? Five models, leakage-safe features and a Streamlit demo.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-EB5E28)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2E7D32)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-FFCC00)
![Prophet](https://img.shields.io/badge/Prophet-1.6-3B5998)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)

<img src="reports/figures/readme_forecast.png" alt="Actual sales, XGBoost forecast and repeat-last-week baseline on the 16-day test window" width="90%">

</div>

---

## Highlights

- **34% less volume error than "repeat last week"** on an untouched 16-day test window (WAPE 13.7% vs. 20.7%), and 22% less than a stronger 4-week weekday average.
- **Paydays lift total sales by about 8%** for three days, peaking at **+17% the day after payday**, not on payday itself.
- **Not every holiday triggers a shopping rush:** sales rise 11% *on* national holidays and 22% before Christmas, but fall about 4% in the three days before an ordinary holiday.
- **Five models compared** on four time-ordered validation windows. Hand-built features mattered more than model complexity: plain Ridge regression beat Prophet.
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
39 features, computed only from days BEFORE the forecast starts
(+ calendar and promotion plan, which are known in advance)
        │
        ▼
5 models + 2 baselines on 4 validation windows of 16 days (28 May - 30 Jul 2017)
        │
        ▼
XGBoost selected ─► one final test on 31 Jul - 15 Aug 2017
```

| Model | Validation RMSLE | Test RMSLE | Test WAPE | Test bias |
|---|---|---|---|---|
| **XGBoost (selected)** | **0.3888** | 0.4119 | 13.7% | -0.5% |
| LightGBM | 0.3892 | 0.4137 | 13.6% | +0.0% |
| CatBoost | 0.3942 | **0.4004** | 14.3% | +2.0% |
| Ridge regression | 0.4161 | 0.4753 | 18.8% | -3.7% |
| Prophet | 0.4404 | 0.4964 | 16.1% | -1.6% |
| Baseline: 4-week weekday average | 0.4517 | 0.5311 | 17.6% | +0.6% |
| Baseline: repeat last week | 0.5230 | 0.6170 | 20.7% | +0.4% |

*RMSLE* measures relative error, so small and large categories both count. *WAPE* is total absolute error divided by total sales.

- **CatBoost scored a better test RMSLE than the selected model.** I kept XGBoost because the choice was made on validation data; switching after seeing the test result would make the test meaningless. The three tree models are close enough that their order can change between periods.
- The model beats the 4-week average in **32 of 33** product families. The largest are also among the most accurate: Grocery I (30% of sales) 11.5% WAPE, Produce (15%) 8.7%.
- Error grows only slightly with distance: about 0.40 RMSLE in the first week and 0.43 in the last days.
- **Promotions are the most useful extra information.** Oil price adds almost nothing over a 16-day horizon.

## 5. What nearly went wrong

**1. "Holiday" learned as "closed".** New Year's Day is a national holiday on which almost every store is closed. Trained on it, the model concluded that holidays mean near-zero sales and forecast the November 2016 holidays about 80% too low. The four validation windows contained no national holiday, so they could not reveal it; an extra test on five holiday windows did. The fix was made before the test window was opened.

**2. Growth that was not growth.** Several families, such as Produce, were barely recorded until mid-2015 and then jumped a thousandfold. Prophet read this as a yearly pattern and forecast Produce almost 8 times too high. Each family now starts when its recording becomes stable.

**3. A fake pre-holiday alcohol boom.** Alcohol sales are zero in every store on almost every Sunday until May 2016, so the product was evidently not on sale. Without excluding those days, the pre-holiday effect for alcohol looked like +95%; the corrected estimate is +28%.

Leakage is also tested directly: replacing all future sales, transactions and oil prices with nonsense must leave every feature unchanged ([`tests/test_pipeline.py`](tests/test_pipeline.py)).

## 6. Limitations

- One 16-day test window in August. Accuracy in December may differ.
- **The model still underestimates paydays:** forecasts were 10-12% too low from 31 July to 2 August, and 12-15% too high on the weekend after the 11 August holiday.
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
│   ├── effects.py            # Payday and holiday effect estimates
│   ├── plots.py
│   └── modeling/             # Baselines, five models, metrics, experiments
├── streamlit_app/        # Interactive demo
├── scripts/              # Rerun experiments, build demo data and README figures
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

To rerun every experiment: `python scripts/run_experiments.py`. Ridge, LightGBM, XGBoost and CatBoost use an NVIDIA GPU automatically when one is available and fall back to the CPU otherwise (Prophet is CPU only). Set `STORE_SALES_DEVICE=cpu` to force the CPU. On the RTX 3060 used here, CatBoost training dropped from about 300 to 29 seconds per validation window.

## 9. Tech stack

Python · pandas · statsmodels · Prophet · scikit-learn · LightGBM · XGBoost · CatBoost · CuPy · SHAP values · Streamlit · Plotly · pytest · GitHub Actions

## Author

**Daffa Nayottama**
[LinkedIn](https://www.linkedin.com/in/daffanayottama/) · [GitHub](https://github.com/ddapppa)
