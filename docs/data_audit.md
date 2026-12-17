# Order audit
Python 3.12.16, NumPy 2.3.5, pandas 2.2.3. Raw shape (4080, 21), 80 exact duplicate rows.

|                      | type    |   missing |
|:---------------------|:--------|----------:|
| order_id             | object  |         0 |
| customer_id          | object  |         0 |
| order_date           | object  |         0 |
| order_hour           | int64   |         0 |
| city                 | object  |         0 |
| city_tier            | object  |         0 |
| cuisine_category     | object  |         0 |
| membership_level     | object  |         0 |
| payment_mode         | object  |         0 |
| weather              | object  |         0 |
| items_count          | int64   |         0 |
| order_value_inr      | int64   |         0 |
| delivery_distance_km | float64 |         0 |
| promised_eta_min     | int64   |         0 |
| actual_delivery_min  | int64   |         0 |
| restaurant_rating    | float64 |       169 |
| customer_age         | float64 |       195 |
| customer_tenure_days | int64   |         0 |
| orders_last_90d      | int64   |         0 |
| avg_order_value_inr  | int64   |         0 |
| refund_requested     | int64   |         0 |

## Numeric summary
|                      |      count |      mean |       std |       min |       25% |       50% |       75% |        max |
|:---------------------|-----------:|----------:|----------:|----------:|----------:|----------:|----------:|-----------:|
| order_hour           | 4080.00000 |  17.28333 |   3.78039 |  10.00000 |  14.00000 |  18.00000 |  20.00000 |   23.00000 |
| items_count          | 4080.00000 |   3.58922 |   1.58362 |   1.00000 |   2.00000 |   3.00000 |   5.00000 |    9.00000 |
| order_value_inr      | 4080.00000 | 397.34387 | 370.39971 |  95.00000 | 244.75000 | 312.00000 | 430.00000 | 8874.00000 |
| delivery_distance_km | 4080.00000 |   4.13203 |   2.36874 |   0.40000 |   2.40000 |   3.70000 |   5.40000 |   14.00000 |
| promised_eta_min     | 4080.00000 |  36.51225 |   9.91718 |  15.00000 |  29.00000 |  35.00000 |  42.00000 |   80.00000 |
| actual_delivery_min  | 4080.00000 |  50.95833 |  18.83966 |  13.00000 |  39.00000 |  49.00000 |  59.00000 |  290.00000 |
| restaurant_rating    | 3911.00000 |   4.08405 |   0.49188 |   2.50000 |   3.70000 |   4.10000 |   4.40000 |    5.00000 |
| customer_age         | 3885.00000 |  40.79768 |  13.88869 |  18.00000 |  28.00000 |  41.00000 |  53.00000 |   65.00000 |
| customer_tenure_days | 4080.00000 | 557.57353 | 293.42154 |   3.00000 | 417.75000 | 588.00000 | 755.00000 | 1309.00000 |
| orders_last_90d      | 4080.00000 |  10.91299 |   5.77506 |   1.00000 |   5.00000 |  13.00000 |  15.00000 |   22.00000 |
| avg_order_value_inr  | 4080.00000 | 370.72034 | 184.17425 | 156.00000 | 262.00000 | 298.50000 | 355.00000 |  963.00000 |
| refund_requested     | 4080.00000 |   0.10686 |   0.30898 |   0.00000 |   0.00000 |   0.00000 |   0.00000 |    1.00000 |

## Cleaning decisions
Keep the first identical observation to avoid weighting the same purchase twice. Parse day-month-year explicitly to avoid ambiguous dates. After deduplication, impute 165 ratings with the median (4.1) to preserve the typical bounded score despite low extremes. Fill 189 ages with the median (41.0) to avoid assigning an extreme age without evidence. Both choices compress variation.

Keep all 4000 distinct orders from 1048 customers, with 427 requests (10.675%). Missing cells after cleaning = 0. The 1.5 IQR fences (-31.0, 705.0) INR flag 410 orders, including 8 at or above INR 4500. Removing all flags would disproportionately erase ordinary high spenders.


## Features
Distance bands in km are near [0,3], local (3,6], far (6,10] and outer above 10. They separate short hops from the long tail. Weekdays start at Monday 0. Negative delay denotes early arrival.

Basic 0, Silver 1 and Gold 2 preserve increasing benefits. Alphabetical coding would place Gold below Silver and reverse their order.

Fit supervised scaling inside each training fold so held-out distributions cannot set its mean or spread. Full-table cleaning statistics and customer segmentation do see all rows by design, a simplifying assumption that should be replaced by training-only fits before deployment.
