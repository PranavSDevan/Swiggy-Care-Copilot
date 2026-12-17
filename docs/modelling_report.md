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

