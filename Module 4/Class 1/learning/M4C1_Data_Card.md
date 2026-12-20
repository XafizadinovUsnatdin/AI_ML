# M4C1 — Superstore Sales Data Card

**Lesson:** M4C1 — Linear Regression and Gradient Descent

**Student file:** `superstore_source.csv` in this folder

## What each row means

A row is one product line within an order. `Sales` is the numeric target for that line. The notebook uses `Quantity`, `Discount`, and `OrderMonth`, derived from `Order Date`. `Order ID` is used only to keep all lines of an order in one split. `Profit` and all other columns are excluded from predictors.

## Issued source and checks

This lesson uses a copy of the file issued for M2C2 at `module_2/class_2/student/colab/superstore_source.csv`; the M2 source file is left untouched. The current issued copy has 9,994 rows and 20 columns. Its observed `Order Date` values use `YYYY-MM-DD` (from 2019-01-03 through 2022-12-30); the notebook parses this exact format with `errors="raise"`. This differs from the older M2 student card's example format, so trust the actual issued file and the explicit format check in C01.

SHA-256 of this M4C1 copy: `3736ad8611053f35d010db944c1c57d5b96cd23a09a0dab68e6d5a06045f1279`.

M2 provenance notes identify the dataset as the public fictional Sample Superstore teaching dataset. Recorded references: [Kaggle catalog](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final), [GitHub mirror](https://github.com/Himanshi252005/Superstore-Sales-Analysis/blob/main/Sample%20-%20Superstore.csv), and [raw mirror file](https://raw.githubusercontent.com/Himanshi252005/Superstore-Sales-Analysis/main/Sample%20-%20Superstore.csv). Public availability is not a confirmed redistribution license; do not republish outside the class without checking the applicable reuse terms. See `module_2/class_2/student/M2_Superstore_Data_Card.md` for the recorded source notes. The exact transformation history from the historical mirror copy to the currently issued M2 file is not established here.

## Modeling boundary

The lesson predicts line-level Sales from the three allowed inputs. A random group holdout is a comparison exercise, not a future time forecast, causal analysis, or claim about a real retailer.
