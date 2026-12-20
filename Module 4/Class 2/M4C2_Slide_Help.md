# M4C2 · Slide text and diagrams

## 1 · Logistic Regression and Probability

Which customers should we call? A customer list and a headset represent a team with limited time for calls. Churn means a customer leaves.

## 2 · How much does a clue tell us?

The group of emails containing “prize” includes 1,600 spam emails and 80 other emails. Within that group, 1,600 out of 1,680 are spam.

## 3 · From score to probability

The sigmoid graph has score on the horizontal axis and churn probability on the vertical axis. Its S-curve rises from near 0 to near 1. At score 0 the probability is 0.50.

## 4 · What does log loss penalize?

The customer left. A prediction of 80% chance of leaving has a small loss. A prediction of 20% has a large loss. Log loss rises as we assign less probability to what happened.

## 5 · Where do we draw the line?

At the 0.50 cutoff, A (0.20) and B (0.40) have no alert. D (0.60) and C (0.80) have alerts. Flag customers at or above the cutoff.

## 6 · Learn on train. Decide on validation.

Reuse the M3 customer split. Fit preprocessing and the model on train. Compare alert rules on validation. Final test stays closed until C6.

## 7 · Which mistakes did we make?

For the four toy customers at cutoff 0.50, the rows give the actual outcome and the columns give the action.

| Actual outcome | No alert | Alert |
|---|---|---|
| Stayed | A · Correct stay | D · False alert (FP) |
| Left | B · Missed churn (FN) | C · Caught churn |

## 8 · Can we trust the helper?

Start with toy data, check the function in Colab, then run on validation. Customer data stays in Colab.

## 9 · Same risks. Three cutoffs.

Move the cutoff among 0.30, 0.50 and 0.70. Compare alerts, false alerts and missed churn using the same validation probabilities.

## 10 · How well does the model rank risk?

The schematic ROC plot puts false positive rate on the horizontal axis and true positive rate on the vertical axis. One cutoff gives one point. The blue staircase lies above the dashed chance diagonal. AUC summarizes how well scores rank customers who leave above those who stay.

## 11 · What moved the score?

In this illustration, two categories of the same field have weights of +0.2 and +0.7. Switching from A to B raises the score by 0.5 when the other inputs stay fixed.

## 12 · Save the decision and its evidence

Save the executed notebook and the validation run ZIP. Reopen both and find your chosen cutoff.
