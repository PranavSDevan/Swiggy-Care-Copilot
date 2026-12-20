# Local API measurements
Start with `python -m uvicorn app:app --host 127.0.0.1 --port 8000` in a fresh process. In a second terminal run `python -m src.verify`. Times include local HTTP and JSON decoding. The first triage request includes encoder loading.

## POST /predict-risk · 1
HTTP 200, 63.523 ms

Request
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
Response
```json
{
  "probability": 0.2534370422363281,
  "threshold": 0.2,
  "flag": true
}
```

## POST /predict-risk · 2
HTTP 200, 30.994 ms

Request
```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```
Response
```json
{
  "probability": 0.04161882773041725,
  "threshold": 0.2,
  "flag": false
}
```

## POST /predict-risk · 3
HTTP 422, 2.653 ms

Request
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
Response
```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {
        "gt": 0
      }
    }
  ]
}
```

## POST /triage · 1
HTTP 200, 4254.964 ms

Request
```json
{
  "text": "my order has not arrived and it is late"
}
```
Response
```json
{
  "category": "late_delivery",
  "confidence": 0.9902998208999634
}
```

## POST /triage · 2
HTTP 200, 62.921 ms

Request
```json
{
  "text": "payment failed twice and money was deducted"
}
```
Response
```json
{
  "category": "payment_failure",
  "confidence": 0.9917801022529602
}
```

## POST /triage · 3
HTTP 422, 4.320 ms

Request
```json
{
  "text": "   "
}
```
Response
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "   ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## POST /ask · 1
HTTP 200, 286.458 ms

Request
```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo"
}
```
Response
```json
{
  "answer": "Order ORD000266 had a delay of 104 minutes. The wallet credit is INR 100. [P01]",
  "trace": [
    {
      "thought": "Verify this order before applying any rule.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply both inclusive P01 thresholds.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "delay_min": 104,
        "amount_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Screen for human review.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "probability": 0.7949624061584473,
        "flag": true
      }
    }
  ]
}
```

## POST /ask · 2
HTTP 200, 90.704 ms

Request
```json
{
  "message": "Will I get compensation for it?",
  "session_id": "demo"
}
```
Response
```json
{
  "answer": "Order ORD000266 had a delay of 104 minutes. The wallet credit is INR 100. [P01]",
  "trace": [
    {
      "thought": "Verify this order before applying any rule.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply both inclusive P01 thresholds.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "delay_min": 104,
        "amount_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Screen for human review.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "probability": 0.7949624061584473,
        "flag": true
      }
    }
  ]
}
```

## POST /ask · 3
HTTP 422, 3.986 ms

Request
```json
{
  "message": "",
  "session_id": "demo"
}
```
Response
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Warm prediction benchmark
| Mode | Orders | Total ms | Mean ms per order |
|---|---:|---:|---:|
| Single | 100 | 2125.4099 | 21.254099 |
| Batch including CSV I/O | 4000 | 171.1814 | 0.042795 |

Maximum absolute difference across 100 original in-memory probabilities = 0.000e+00. CSV round trip over all rows = 1.110e-16.

A live chat needs one response as soon as the order is identified.  
The nightly proactive review queue can score all completed orders together.  
Batch processing spreads feature setup and model dispatch over thousands of orders.  
Neither mode can screen before arrival because actual delivery time is required.

