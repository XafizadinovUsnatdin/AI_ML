# M3C6 — My analysis

## r1_prediction

If we replace a blank payment with 0, we tell the computer that the customer got free service. A blank actually means missing or unknown information. Imputing with 0 changes the true meaning and ruins calculations like average monthly charges.

## r1_finding

A blank payment becomes a number during the imputation step. Here, missing TotalCharges values are filled with the training median of 1422.10. An example feature made is charge_per_month (TotalCharges / tenure). Two original fields kept are PhoneService and InternetService. TotalCharges_missing is an extra flag column so the model remembers which values were originally blank.

## r1_compare_prediction

One-hot encoding makes more columns because every category gets its own column. Ordinal encoding keeps one column and uses numbers. Scaling changes numbers to a standard scale, but the customer with the highest tenure stays the highest.

## r1_comparison

On validation data, StandardScaler gave 78.2% accuracy (1102 out of 1409 correct) and 0.5608 F1 score. No scaling gave 76.9% accuracy (1084 out of 1409 correct) and 0.5297 F1 score. For encoding, ordinal encoding reached 78.9% accuracy and one-hot reached 78.8% accuracy. Both gave the exact same recall of 0.5535, and the evaluation data size (1409 rows) stayed the same.

## r1_boundary

Fit belongs only on training data. This ensures the model learns averages and categories only from training examples. Next inputs or validation data use transform only so we test on fresh, unseen data without cheating. The pipeline builder stays unfitted so we can reuse it cleanly for new folds.

## r2_prediction

If we remove features, accuracy should stay about the same, but the model becomes simpler. If we balance classes or lower the decision cutoff, recall will go up (we catch more churners), but precision will go down (more false alarms).

## r2_selection

Using all 50 features gave 79.1% accuracy and 0.5655 F1 score. Selecting 12 features with Mutual Information (MI12) gave 78.7% accuracy, but improved F1 score to 0.5787 and recall to 0.5508. The feature Contract_Month-to-month had the highest Mutual Information score of 0.0955.

## r2_balance

Baseline Logistic Regression gave 79.4% accuracy, 0.5455 recall, and 0.5845 F1 score. When we used Random Over-Sampling (ROS), recall jumped to 0.8075, but precision dropped to 0.4927. Lowering the decision cutoff to 0.4 gave a great trade-off: 0.6765 recall, 0.5776 precision, and the highest overall F1 score of 0.6232.

## r2_recommendation

I recommend using the baseline Logistic Regression model with a cutoff of 0.4. It achieved 0.6765 recall and 0.6232 F1 score on validation data without making up synthetic rows. One limitation is that this was tested on only 1409 validation rows; customer habits and deals can change over time, so we must monitor the model in production.

## r2_cv

In 5-fold cross-validation, KFold5 had an average accuracy of 0.8001 (std 0.0105) and F1 of 0.5889 (std 0.0240). Stratified5 had an average accuracy of 0.8009 (std 0.0097) and F1 of 0.5881 (std 0.0230). This check proves the model is stable across different folds, but it cannot prove how the model works on future years if customer behavior changes.

## r2_leakage

In the leakage check, scaling on combined data (5634 rows) vs training data only (4225 rows) produced different means (tenure mean 32.35 vs 32.61). However, both gave the exact same validation accuracy (78.2%) and F1 (0.5299) in this simple test. Even so, fitting on validation data is wrong and dangerous because in other models it causes big cheating (data leakage).

## r3_prediction

No. A missing column breaks the whole table shape and must be stopped by the guard. A new category value is just a new word inside an existing column, which our encoder can handle by ignoring it.

## r3_input

The schema guard checks that column names and order match exactly, and returns a clean copy. The encoder handles new category values by giving them zeros. Future checks should also verify data types and number ranges.

## r3_chain

The new row must use the already fitted pipeline because it must use the same training rules (like the 1422.10 median and learned scaling). If we fit again on a single new customer, the calculations break.

## final_analysis

We kept a strict boundary: fit only on 4225 training rows and evaluate on 1409 validation rows. StandardScaler improved Logistic Regression accuracy to 78.2% and F1 to 0.5608 over raw data (76.9% and 0.5297). In Round 2, setting the cutoff to 0.4 gave the best results: 78.3% accuracy, 0.6765 recall, and 0.6232 F1 score. Stratified 5-fold cross-validation confirmed stable results with 80.1% average accuracy. A key limit is that customer behavior changes over time, so we must monitor predictions after launch.

## help_used

I used the AI prompt to write schema_guard, passed all 10 unit tests, and tested new synthetic inputs. I also checked the lab guide and repair bank notes to make sure every step was clean and reproducible.

## own_explanation

I explained how the pipeline works: schema_guard checks the table columns first, then the pipeline cleans and scales the data. The hardest question was why the data leakage experiment gave the same score; the answer is that the slight mean shift was too small to flip predictions across the 0.5 line in this linear model, but in bigger models leakage causes serious false optimism.
