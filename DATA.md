# Data

`data/retail_store_inventory.csv` is the **Retail Store Inventory Forecasting Dataset** by Anirudh Chauhan on Kaggle:
https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset

> **Licence: check before publishing.** The licence terms were not verified when this repo was prepared.
> Open the Kaggle page, read the licence line, and keep the CSV in the repo only if it allows redistribution
> (with attribution if required). If it does not, delete the CSV, keep `data/.gitkeep`, and let users download it:
> `kaggle datasets download -d anirudhchauhan/retail-store-inventory-forecasting-dataset --unzip -p data`.
> The code is MIT-licensed (see `LICENSE`); that licence does not cover the dataset.

## Shape
73,100 rows x 15 columns: 731 days (2022-01-01 to 2024-01-01) x 5 stores x 20 products. No missing values, duplicates or negative values.

## It is synthetic (and close to random)
Run `python src/diagnostics.py`. Daily sales have ~0 autocorrelation and no weekly pattern, all 100 series have the same level
within sampling noise, and `Category`, `Region` and `Seasonality` are random labels (each product appears under all five
categories; the season label ignores the calendar). `Demand Forecast` is generated from `Units Sold` (correlation 0.997, WAPE 6.1%) and is
excluded from every model as leakage. Results on this data show pipeline correctness, not real-world forecasting skill.
