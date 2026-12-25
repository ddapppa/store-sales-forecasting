<div align="center">

# Store Sales Forecasting: Paydays, Holidays and the Next 16 Days

**How much do paydays and holidays really lift supermarket sales, and can a model beat "same as last week"? Five models, leakage-safe features and a Streamlit demo.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-2E7D32)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)
[![tests](https://github.com/ddapppa/store-sales-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/ddapppa/store-sales-forecasting/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Daffa%20Nayottama-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/daffanayottama/)

</div>

<div align="center">
<img src="reports/figures/demo.gif" alt="Demo: 16-day forecast for all stores, then one store and one product family, payday and holiday effects, and the model comparison" width="90%">
<br><sub>Local Streamlit demo (interface in Indonesian): 16-day forecast per store and product family → payday and holiday effects → model comparison.</sub>
</div>

---

## Highlights

- **38% less volume error than "repeat last week"** on a 16-day test window (WAPE 12.9% vs. 20.7%), and 27% less than a stronger 4-week weekday average.
- **Paydays lift total sales by about 8%** for three days. Shopping peaks the day *after* payday (**+17%** compared with ten days after payday), not on payday itself.
- **Not every holiday triggers a shopping rush:** sales rise 11% *on* national holidays and 22% before Christmas, but fall about 4% in the three days before an ordinary holiday.
- **Five models compared** on four time-ordered validation windows. LightGBM and XGBoost tie for first place; the final forecast averages LightGBM with a small neural network that is just as accurate but learns in a different way.
- **Hand-built features mattered more than model complexity:** plain Ridge regression comes within 3% of LightGBM and is 12% better than Prophet (validation error).
- **Five data traps found and fixed**, including a corrupted promotion plan on the very first day to forecast ([details](#5-what-nearly-went-wrong)).

---

## 1. Problem

In Indonesia, shopping surges before Eid and after the holiday bonus is paid. A store that misjudges the surge loses twice: empty shelves during the rush, unsold stock after it. That was the inspiration for this project. The data comes from **Corporación Favorita, a supermarket chain in Ecuador**, so every number below describes Ecuador, not Indonesia.

Three questions:

1. Do sales rise around holidays and paydays, and by how much?
2. Which product categories react the most, and which do not?
3. How accurately can the next 16 days be forecast, compared with a naive guess?

## 2. Data

[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) (Kaggle): 3,000,888 daily records, 54 stores, 33 product families, January 2013 to August 2017, plus holidays, promotions, transactions and oil prices. The data is **not** included in this repository.

## 3. How Much Do Paydays and Holidays Matter?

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

## 4. Forecasting Results

```
Sales, promotions, holidays, transactions, oil price
        │
        ▼
Cleaning: closed stores, products not on sale, corrupted promotion plan
        │
        ▼
83 features, computed only from days BEFORE the forecast starts
(+ calendar and promotion plan, which are known in advance)
        │
        ▼
5 models, 1 combined model and 2 baselines
on 4 validation windows of 16 days (28 May - 30 Jul 2017)
        │
        ▼
Combined model selected ─► final test on 31 Jul - 15 Aug 2017
```

| Model | Validation RMSLE | Test RMSLE | Test WAPE | Test bias |
|---|---|---|---|---|
| **Combined model (selected)** | **0.3729** | **0.3865** | **12.9%** | +0.4% |
| LightGBM | 0.3759 | 0.3917 | 12.6% | +0.6% |
| Neural network | 0.3759 | 0.3883 | 14.2% | +0.5% |
| XGBoost | 0.3760 | 0.3922 | 13.0% | +1.2% |
| CatBoost | 0.3779 | 0.3924 | 13.0% | +1.4% |
| Ridge per category | 0.3810 | 0.4087 | 14.4% | +2.4% |
| Ridge regression | 0.3854 | 0.4100 | 14.6% | +2.9% |
| Prophet | 0.4401 | 0.4966 | 16.1% | -1.5% |
| Baseline: 4-week weekday average | 0.4517 | 0.5311 | 17.6% | +0.6% |
| Baseline: repeat last week | 0.5230 | 0.6170 | 20.7% | +0.4% |

*RMSLE* measures relative error, so small and large categories both count. *WAPE* is total absolute error divided by total sales.

<p align="center"><img src="reports/figures/readme_forecast.png" alt="Actual sales, combined model forecast and repeat-last-week baseline on the 16-day test window" width="90%"></p>

The **combined model** is the average of two forecasts that are equally accurate on their own but learn in different ways:

- **LightGBM** forecasts every store-category pair separately. Two of its features are the forecast of a very simple linear model: recent sales level plus weekday, payday, holiday and promotion effects. LightGBM only has to learn where that simple forecast goes wrong.
- **A small neural network** (PyTorch, about 55,000 weights) forecasts the 33 categories of a store together, so the forecast for one category can react to the others. For each category it returns the chance of any sale and the size of that sale.

Their errors fall in different places and partly cancel out, so the average beats both in all four validation windows (RMSLE 0.3729 vs. 0.3759).

Two of these ideas come from people working on the same competition: training a network on whole store-days with a separate chance-of-sale output is from [Rouaa Naim's notebook](https://www.kaggle.com/code/rouaanaim/store-sales-neural-demand-forecasts), and adding a linear model per category is from [Marvin O's notebook](https://www.kaggle.com/code/marvinoka4/backtesting-store-sales-one-holdout-is-not-enough). Only the ideas were used; no code was copied.

### Four Versions

| Version | Selected model | Validation RMSLE | Test RMSLE | Test WAPE | What changed |
|---|---|---|---|---|---|
| 1 | XGBoost | 0.3888 | 0.4119 | 13.7% | Starting point |
| 2 | Average of two XGBoost models | 0.3785 | 0.3910 | 13.2% | Training data up to the last days before the forecast, more weight on recent days, features on past paydays, daily lags and promotion changes |
| 3 | Average of three models | 0.3756 | 0.3881 | 13.4% | Extra features for one XGBoost model per category, plus a LightGBM model that forecasts day by day |
| 4 | LightGBM + neural network | 0.3729 | 0.3865 | 12.9% | Closed stores and a corrupted promotion plan repaired, linear forecast as a feature, neural network; two older models removed |

Version 4 improves RMSLE, WAPE and bias on the test window, although the RMSLE gain is small (0.3881 to 0.3865). Total bias falls from +2.9% to +0.4%. Two results are worth knowing: the payday forecast for 31 July to 2 August got slightly worse (see section 7), and LightGBM alone has a slightly lower test WAPE (12.6%). The combined model was still kept, because the rule was fixed in advance: lowest validation RMSLE.

**The test window was opened four times**, once per version. Every choice was made on validation data, but the idea of working on paydays came partly from the first test, so the final result may be slightly optimistic. Earlier results are kept in `reports/tables/` ([first](reports/tables/holdout_scores_first_version.csv), [second](reports/tables/holdout_scores_second_version.csv), [third](reports/tables/holdout_scores_third_version.csv)).

### How Much Lower Could the Error Go?

Daily sales of one category in one store are partly random. As a thought experiment, the test forecast was corrected with the *true* average of every category per day, every store per day and every store-category pair: 3,174 numbers that no forecast could know. RMSLE still only falls from 0.39 to 0.33. What remains is the day-to-day variation of single store-category pairs, which this data barely explains.

### Other Findings

- The model beats the 4-week average in **31 of 33** product families; the other two make up less than 0.1% of sales. The largest are also among the most accurate: Grocery I (30% of sales) 10.1% WAPE, Produce (15%) 8.0%.
- Error grows only slightly with distance: about 0.37 RMSLE in the first week and 0.40 in the last three days.
- **Promotions are the most useful extra information,** followed by paydays. Oil price and transaction counts add nothing over a 16-day horizon.

## 5. What Nearly Went Wrong

**1. "Holiday" learned as "closed".** New Year's Day is a national holiday on which almost every store is closed. Trained on it, the model concluded that holidays mean near-zero sales and forecast the November 2016 holidays about 80% too low. The four validation windows contained no national holiday, so they could not reveal it; an extra test on five holiday windows did. The fix was made before the test window was opened, and holiday features now help in all five holiday windows.

**2. Growth that was not growth.** Several families, such as Produce, were barely recorded until mid-2015 and then jumped a thousandfold. Prophet read this as a yearly pattern and forecast Produce almost 8 times too high. Each family now starts when its recording becomes stable.

**3. A fake pre-holiday alcohol boom.** Alcohol sales are zero in every store on almost every Sunday until May 2016, so the product was evidently not on sale. Without excluding those days, the pre-holiday effect for alcohol looked like +95%; the corrected estimate is +28%.

**4. "Closed" read as "unwanted".** Six stores closed for 23 to 110 days, and alcohol was not sold on the two election weekends of 2017. The data records all of this as zero sales, exactly like products nobody wants. These days are now marked as "not recorded" before any feature is computed.

**5. A corrupted promotion plan on the first day to forecast.** Large stores always promote far more products than small ones, except on 16 August 2017, the first day of Kaggle's forecast period: every store suddenly has 501 to 639 promoted products (normally 173 to 450), in almost reversed order. Two public notebooks, by Marvin O and Rouaa Naim, pointed me to this day; the validation and test windows contain nothing like it, so no score could have warned me. In a simulation that gives one Wednesday of the test window the same corrupted plan, the error of LightGBM on that day rises from 0.380 to 0.686 RMSLE; with the automatic repair it is 0.398.

<p align="center"><img src="reports/figures/readme_promotions.png" alt="Promoted products per store on a usual Wednesday and on 16 August 2017" width="80%"></p>

Leakage is also tested directly: replacing all future sales, transactions and oil prices with nonsense must leave every feature unchanged ([`tests/test_pipeline.py`](tests/test_pipeline.py)).

## 6. Demo App

The Streamlit app (interface in Indonesian) has three pages:

- **Forecast:** pick a store, a product family and a period. On the test window, the forecast is shown next to what really happened and next to "repeat last week"; for 16-31 August 2017 it is a pure forecast. Daily numbers can be downloaded as CSV.
- **Payday and holiday effects:** the effect on every product family, with families shown in grey when the evidence is too weak.
- **Model comparison:** validation and test scores of all models.

The app runs locally only, because its data is built from the Kaggle files, which are not included in this repository.

## 7. Limitations

- One 16-day test window in August, opened four times (see section 4). Accuracy in December may differ.
- **The model still underestimates paydays:** forecasts were 8-11% too low from 31 July to 2 August, and 12-15% too high on the weekend after the 11 August holiday.
- Promotion plans are assumed to be known 16 days ahead.
- Rarely sold families (books, home appliances, baby care) are not forecast reliably at daily level.
- The effects are associations after adjustment, not proof of cause. They should not be transferred to Indonesia without local data.

## 8. Project Structure

```
├── notebooks/            # 01 EDA, 02 effects, 03 baseline, 04 modeling, 05 evaluation
├── src/                  # Reusable code called by the notebooks and the app
│   ├── data.py               # Loading, sales panel, recording checks, repairs
│   ├── calendar_features.py  # Holidays (including transferred ones) and paydays
│   ├── features.py           # Leakage-safe features and training sets
│   ├── calendar_ridge.py     # Simple linear forecast, used as a feature and as a model
│   ├── effects.py            # Payday and holiday effect estimates
│   ├── plots.py
│   └── modeling/             # Baselines, models, neural network, blend, metrics
├── streamlit_app/        # Interactive demo
├── scripts/              # Rerun experiments, build demo data, figures and a submission file
├── tests/                # Leakage, calendar, metric and model tests on synthetic data
├── reports/              # Figures and result tables
├── docs/                 # Project story (Indonesian)
├── data/                 # Kaggle files go into data/raw/ (not versioned)
└── .github/workflows/    # Runs the tests on every push
```

## 9. How to Run

```bash
git clone https://github.com/ddapppa/store-sales-forecasting.git
cd store-sales-forecasting
conda create -n store-sales python=3.11
conda activate store-sales
pip install -r requirements.txt
pip install -r requirements-gpu.txt                       # optional, NVIDIA GPU only
python -m ipykernel install --user --name store-sales     # kernel used by the notebooks
```

1. Join the competition on Kaggle, download the data and extract the CSV files into `data/raw/`.
2. Run the notebooks in order, from `01_eda.ipynb` to `05_evaluation.ipynb`.
3. Build the demo data and start the app:

```bash
python scripts/build_app_data.py
streamlit run streamlit_app/app.py
```

Run the tests with `pytest`. They use small synthetic data, so no download is needed, and GitHub Actions runs them on every push.

To rerun every experiment: `python scripts/run_experiments.py`. Ridge, LightGBM, XGBoost, CatBoost and the neural network use an NVIDIA GPU automatically when one is available and fall back to the CPU otherwise (Prophet is CPU only). Set `STORE_SALES_DEVICE=cpu` to force the CPU, or `STORE_SALES_DEVICE=shared` to train only the light neural network on the GPU and everything else on the CPU. In an early comparison on an RTX 3060, CatBoost training dropped from about 300 to 29 seconds per validation window.

## 10. Tech Stack

Python · pandas · statsmodels · Prophet · scikit-learn · LightGBM · XGBoost · CatBoost · PyTorch · CuPy · SHAP values · Streamlit · Plotly · pytest · GitHub Actions

## 11. Further Reading (Indonesian)

- [`docs/storytelling.md`](docs/storytelling.md): the project told as a story, with the decisions that mattered most
- [`notebooks/00_problem_definition.md`](notebooks/00_problem_definition.md): problem definition, success metrics and known limits

## License

The code is released under the [MIT License](LICENSE). The Kaggle data is not included and remains subject to the [competition rules](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/rules).

## Author

**Daffa Nayottama**
[LinkedIn](https://www.linkedin.com/in/daffanayottama/) · [GitHub](https://github.com/ddapppa) · daffanayottama123@gmail.com
