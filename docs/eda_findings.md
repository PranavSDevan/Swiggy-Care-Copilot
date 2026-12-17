# Exploratory findings
Unique orders before imputation. Missing observations are excluded per statistic. Fences extend 1.5 IQR beyond each quartile.

|                      |     min |       Q1 |   median |       Q3 |       max |    skew |    lower |    upper |   outliers |
|:---------------------|--------:|---------:|---------:|---------:|----------:|--------:|---------:|---------:|-----------:|
| order_value_inr      | 95.0000 | 245.0000 | 311.0000 | 429.0000 | 8874.0000 | 12.5939 | -31.0000 | 705.0000 |   410.0000 |
| delivery_distance_km |  0.4000 |   2.4000 |   3.7000 |   5.4000 |   14.0000 |  1.0649 |  -2.1000 |   9.9000 |   105.0000 |
| actual_delivery_min  | 13.0000 |  39.0000 |  49.0000 |  59.0000 |  290.0000 |  2.5992 |   9.0000 |  89.0000 |   105.0000 |
| restaurant_rating    |  2.5000 |   3.7000 |   4.1000 |   4.4000 |    5.0000 | -0.1368 |   2.6500 |   5.4500 |    12.0000 |

order_value_inr has the largest absolute sample skew, driven by the long upper tail relative to the central half.

## Pearson correlation with refund requests
|                      |   refund_requested |
|:---------------------|-------------------:|
| refund_requested     |            1.00000 |
| actual_delivery_min  |            0.33225 |
| restaurant_rating    |           -0.12260 |
| order_hour           |            0.07837 |
| items_count          |            0.05033 |
| avg_order_value_inr  |            0.03662 |
| orders_last_90d      |           -0.03641 |
| customer_tenure_days |           -0.01752 |
| delivery_distance_km |            0.01606 |
| promised_eta_min     |            0.01432 |
| customer_age         |           -0.00740 |
| order_value_inr      |            0.00317 |

## Refunds by group

| city_tier   |     size |     sum |   refund % |
|:------------|---------:|--------:|-----------:|
| Metro       | 3183.000 | 320.000 |     10.053 |
| Tier-2      |  817.000 | 107.000 |     13.097 |


| payment_mode     |     size |     sum |   refund % |
|:-----------------|---------:|--------:|-----------:|
| Card             |  743.000 |  80.000 |     10.767 |
| Cash on Delivery |  694.000 |  84.000 |     12.104 |
| UPI              | 2157.000 | 217.000 |     10.060 |
| Wallet           |  406.000 |  46.000 |     11.330 |


| weather   |     size |     sum |   refund % |
|:----------|---------:|--------:|-----------:|
| Clear     | 3230.000 | 314.000 |      9.721 |
| Rain      |  770.000 | 113.000 |     14.675 |


