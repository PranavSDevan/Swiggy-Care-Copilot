# Refund screening
## Customer segmentation
Standardized histories, one row per customer (1048). Each fit uses ten initializations.

|       K |    inertia |   silhouette |
|--------:|-----------:|-------------:|
| 2.00000 | 1473.63382 |      0.53369 |
| 3.00000 |  465.90615 |      0.70005 |
| 4.00000 |  362.44799 |      0.58247 |
| 5.00000 |  305.30219 |      0.57699 |
| 6.00000 |  260.35691 |      0.49184 |

K=3 maximizes silhouette and gives a pronounced elbow in inertia. Further splits buy much smaller reductions in within-cluster variation and weaken separation.

| segment         |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   customers |   refund % |
|:----------------|------------------:|----------------------:|-----------------------:|------------:|-----------:|
| New occasional  |            2.2213 |              325.9481 |                60.9863 |    366.0000 |    11.4074 |
| Premium baskets |            5.1222 |              740.0037 |               510.9926 |    270.0000 |    12.7778 |
| Regulars        |           14.0049 |              278.5850 |               704.5728 |    412.0000 |     9.9040 |

Means weight customers equally. Refund percentages weight orders equally.

## Stratified split
|   refund_requested |   train |   test |
|-------------------:|--------:|-------:|
|                  0 |    2858 |    715 |
|                  1 |     342 |     85 |

Always declining to flag gives 89.375% accuracy. The negative class dominates the sample. This rule misses every refund despite its high accuracy.

## Search
ROC AUC measures how often a positive outranks a negative without rewarding a constant majority prediction. Both searches use the same five stratified training folds.

- GridRF evaluated 9 combinations. Best parameters `{'max_depth': 4, 'min_samples_leaf': 15}`, CV AUC 0.763770.

- RandomXGB evaluated 10 combinations. Best parameters `{'subsample': 1.0, 'n_estimators': 60, 'max_depth': 2, 'learning_rate': 0.08}`, CV AUC 0.775290.

## Test metrics at 0.50 and training diagnostics
|           |         TN |       FP |        FN |        TP |   precision |   recall |       F1 |      AUC |   train_AUC |       CV |       SD |      gap | overfit   |
|:----------|-----------:|---------:|----------:|----------:|------------:|---------:|---------:|---------:|------------:|---------:|---------:|---------:|:----------|
| Logistic  | 713.000000 | 2.000000 | 67.000000 | 18.000000 |    0.900000 | 0.211765 | 0.342857 | 0.791082 |    0.789266 | 0.762486 | 0.024669 | 0.026780 | limited   |
| Forest    | 714.000000 | 1.000000 | 70.000000 | 15.000000 |    0.937500 | 0.176471 | 0.297030 | 0.748359 |    1.000000 | 0.728949 | 0.023655 | 0.271051 | likely    |
| XGB       | 708.000000 | 7.000000 | 67.000000 | 18.000000 |    0.720000 | 0.211765 | 0.327273 | 0.706639 |    1.000000 | 0.717615 | 0.021329 | 0.282385 | likely    |
| GridRF    | 715.000000 | 0.000000 | 70.000000 | 15.000000 |    1.000000 | 0.176471 | 0.300000 | 0.780239 |    0.820620 | 0.763770 | 0.032964 | 0.056851 | likely    |
| RandomXGB | 714.000000 | 1.000000 | 68.000000 | 17.000000 |    0.944444 | 0.200000 | 0.330097 | 0.793731 |    0.819564 | 0.775290 | 0.031408 | 0.044274 | limited   |

Each row includes the full confusion matrix in actual-negative then actual-positive order (TN, FP / FN, TP). Gap is training minus mean CV AUC. Above 0.05 is a descriptive warning, not a statistical test. Best untuned model = Logistic. Champion = RandomXGB, selected across all five candidates by mean CV AUC alone.

## Cost of decisions
|         |        TN |       FP |       FN |       TP |   precision |   recall |      F1 |        INR |
|--------:|----------:|---------:|---------:|---------:|------------:|---------:|--------:|-----------:|
| 0.20000 | 653.00000 | 62.00000 | 46.00000 | 39.00000 |     0.38614 |  0.45882 | 0.41935 | 6450.00000 |
| 0.30000 | 696.00000 | 19.00000 | 59.00000 | 26.00000 |     0.57778 |  0.30588 | 0.40000 | 7365.00000 |
| 0.40000 | 712.00000 |  3.00000 | 65.00000 | 20.00000 |     0.86957 |  0.23529 | 0.37037 | 7845.00000 |
| 0.50000 | 714.00000 |  1.00000 | 68.00000 | 17.00000 |     0.94444 |  0.20000 | 0.33010 | 8175.00000 |

At INR 15 per false alarm and INR 120 per miss, choose 0.2. Choosing on this holdout makes the minimum cost optimistic and requires independent validation.

## Regularization and interpretation
With standardized inputs, liblinear and C=1, L1 has 10 exact zeros versus 0 for L2. L1 removes delivery_distance_km, promised_eta_min, actual_delivery_min, delay_ratio, value_per_item, cuisine_category_North Indian, payment_mode_Wallet, distance_band_local, segment_Premium baskets, segment_Regulars.

Untuned forest OOB accuracy = 0.903438. Test permutation scores measure ROC AUC loss over ten shuffles for reporting only.

|                      |   impurity |   AUC drop |       SD |
|:---------------------|-----------:|-----------:|---------:|
| delay_ratio          |   0.105182 |   0.054468 | 0.018675 |
| delay_min            |   0.102438 |   0.037056 | 0.015411 |
| actual_delivery_min  |   0.089043 |   0.022499 | 0.010090 |
| order_value_inr      |   0.055305 |   0.002453 | 0.008612 |
| value_per_item       |   0.054155 |   0.001272 | 0.006866 |
| customer_tenure_days |   0.052480 |   0.001005 | 0.004208 |
| restaurant_rating    |   0.052056 |   0.024803 | 0.012546 |
| avg_order_value_inr  |   0.051332 |  -0.004939 | 0.006110 |
| delivery_distance_km |   0.050920 |  -0.005617 | 0.010844 |
| promised_eta_min     |   0.046534 |  -0.002111 | 0.010275 |

Delay and its ratio measure broken delivery promises, so a strong contribution is plausible. Restaurant scores may reflect service quality, while raw delivery time can duplicate information in delay.

No clear independent signal (mean drop at most one shuffle SD) for order_value_inr, value_per_item, customer_tenure_days, avg_order_value_inr, delivery_distance_km, promised_eta_min. Shared predictors can mask real effects. In the generator, raw time, distance and basket prices have no direct effect conditional on the actual risk drivers.

## City tier fairness at 0.2
|              | n     | positives   |   flag_rate |   recall |   precision |     FPR |
|:-------------|:------|:------------|------------:|---------:|------------:|--------:|
| Metro        | 634.0 | 67.0        |     0.10726 |  0.43284 |     0.42647 | 0.06878 |
| Tier-2       | 166.0 | 18.0        |     0.19880 |  0.55556 |     0.30303 | 0.15541 |
| Absolute gap | —     | —           |     0.09154 |  0.12272 |     0.12344 | 0.08662 |

Indicative only given the small positive counts. Equalized odds involves recall and false positive rate. Precision is also shown. Using a provisional five percentage point tolerance, flag_rate is concerning, recall is concerning, precision is concerning, FPR is concerning. Collect additional Tier-2 outcomes and try training-fold reweighting by tier and class, then reassess gaps on a fresh sample.

