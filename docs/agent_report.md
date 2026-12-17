# Care agent
## Ordered rules
| Condition | Action |
|---|---|
| Blank or invalid ORD token | Politely stop before tools |
| Explicit ID, or lateness or credit with remembered ID | Look up first regardless of class. Stop on lookup error |
| Found | Check P01, then estimate risk |
| Earlier question | Lead with closest user turn |
| Identity or introduction | Lead with facts or acknowledgement |
| Otherwise no ID, policy terms or a non-late question outside the late queue | Search policy. Lateness with an order keeps P01 first |
| Remaining known order | Return P01 calculation |

Perception assigns a queue. Each trace records a short rule, input and observed output. The mock quotes the first eligible result. The buffer counts whitespace words before the current turn. Recall searches past user messages only.

## One continuous session

### Turn 1
- User — Hi, I am Aarav from Pune.
- Agent — Thank you for introducing yourself. How can I help with your order? [MEMORY]
- Tools — none
- Buffer — 0 words. Older messages dropped — False
- Recalled turns (cosine) — none

### Turn 2
- User — My order ORD000266 was very late.
- Agent — Order ORD000266 had a delay of 104 minutes. The wallet credit is INR 100. [P01]
- Tools — get_order_details, check_delay_compensation, predict_refund_risk
- Buffer — 19 words. Older messages dropped — False
- Recalled turns (cosine) — 1 (0.152351) Hi, I am Aarav from Pune.

### Turn 3
- User — Will I get any compensation for it?
- Agent — Order ORD000266 had a delay of 104 minutes. The wallet credit is INR 100. [P01]
- Tools — get_order_details, check_delay_compensation, predict_refund_risk
- Buffer — 40 words. Older messages dropped — False
- Recalled turns (cosine) — 2 (0.113161) My order ORD000266 was very late. / 1 (0.045136) Hi, I am Aarav from Pune.

### Turn 4
- User — Also what is the refund timeline for UPI?
- Agent — Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- Tools — search_policy
- Buffer — 62 words. Older messages dropped — False
- Recalled turns (cosine) — 2 (0.270697) My order ORD000266 was very late. / 3 (0.217788) Will I get any compensation for it?

### Turn 5
- User — Can I use two promo codes next time?
- Agent — Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- Tools — search_policy
- Buffer — 115 words. Older messages dropped — False
- Recalled turns (cosine) — 2 (0.239860) My order ORD000266 was very late. / 3 (0.153262) Will I get any compensation for it?

### Turn 6
- User — How do I change my registered mobile number?
- Agent — The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- Tools — search_policy
- Buffer — 150 words. Older messages dropped — False
- Recalled turns (cosine) — 5 (0.220298) Can I use two promo codes next time? / 2 (0.134728) My order ORD000266 was very late.

### Turn 7
- User — Do Gold members get free delivery?
- Agent — Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- Tools — search_policy
- Buffer — 145 words. Older messages dropped — True
- Recalled turns (cosine) — 2 (0.192119) My order ORD000266 was very late. / 3 (0.187873) Will I get any compensation for it?

### Turn 8
- User — The app freezes on the cart page.
- Agent — For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- Tools — search_policy
- Buffer — 115 words. Older messages dropped — True
- Recalled turns (cosine) — 2 (0.188172) My order ORD000266 was very late. / 7 (0.129605) Do Gold members get free delivery?

### Turn 9
- User — What is the cancellation fee after the restaurant accepts?
- Agent — An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- Tools — search_policy
- Buffer — 148 words. Older messages dropped — True
- Recalled turns (cosine) — 4 (0.324125) Also what is the refund timeline for UPI? / 7 (0.306508) Do Gold members get free delivery?

### Turn 10
- User — Is Cash on Delivery allowed for a 2500 rupee order?
- Agent — Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- Tools — search_policy
- Buffer — 131 words. Older messages dropped — True
- Recalled turns (cosine) — 7 (0.419972) Do Gold members get free delivery? / 9 (0.230250) What is the cancellation fee after the restaurant accepts?

### Turn 11
- User — Remind me which order I complained about and what is my name?
- Agent — Your name is Aarav. Your city is Pune. Your last verified order is ORD000266. [MEMORY]
- Tools — none
- Buffer — 134 words. Older messages dropped — True
- Recalled turns (cosine) — 2 (0.492157) My order ORD000266 was very late. / 3 (0.188000) Will I get any compensation for it?

### Turn 12
- User — What did I ask earlier about changing my number?
- Agent — On turn 6 you asked “How do I change my registered mobile number?” [MEMORY]
- Tools — none
- Buffer — 120 words. Older messages dropped — True
- Recalled turns (cosine) — 6 (0.555209) How do I change my registered mobile number? / 11 (0.305899) Remind me which order I complained about and what is my name?

The key-fact dictionary supplies the ID on turn 3 and both name and ID on turn 11. Vector recall supplies turn 6 on turn 12, even though its message is outside the recent view.

## Independent scenarios and validation
|   # | Message                                         | Actions                                                          | INR   | Answer                                                                                                                                                                                                                                                           | Match   |
|----:|:------------------------------------------------|:-----------------------------------------------------------------|:------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------|
|   1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 100   | Order ORD000266 had a delay of 104 minutes. The wallet credit is INR 100. [P01]                                                                                                                                                                                  | True    |
|   2 | Order ORD000047 arrived late                    | get_order_details, check_delay_compensation, predict_refund_risk | 50    | Order ORD000047 had a delay of 58 minutes. The wallet credit is INR 50. [P01]                                                                                                                                                                                    | True    |
|   3 | ORD000009 reached after a long wait             | get_order_details, check_delay_compensation, predict_refund_risk | 50    | Order ORD000009 had a delay of 30 minutes. The wallet credit is INR 50. [P01]                                                                                                                                                                                    | True    |
|   4 | ORD000001 was a bit late                        | get_order_details, check_delay_compensation, predict_refund_risk | 0     | Order ORD000001 had a delay of 29 minutes. The wallet credit is INR 0. [P01]                                                                                                                                                                                     | True    |
|   5 | ORD000002 was fine, just checking the status    | get_order_details, check_delay_compensation, predict_refund_risk | 0     | Order ORD000002 had a delay of 8 minutes. The wallet credit is INR 0. [P01]                                                                                                                                                                                      | True    |
|   6 | ORD999999 never reached me                      | get_order_details                                                | —     | Sorry, I could not find that order. Please check the ID.                                                                                                                                                                                                         | True    |
|   7 | Where is ORD00026?                              | none                                                             | —     | Please check the order ID. Use ORD followed by exactly six digits.                                                                                                                                                                                               | True    |
|   8 | How long does a card refund take?               | search_policy                                                    | —     | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True    |
|   9 | (whitespace)                                    | none                                                             | —     | Please enter a message so I can help.                                                                                                                                                                                                                            | True    |

## Why one agent
One controller can enforce a single validation order for four small tools.  
Keeping one session avoids reconciling conflicting customer facts.  
The decision trace makes each credit boundary easy to audit.  
Separate teams or different access permissions would justify a split.  
A triage agent could forward the category and verified ID to an order specialist.  
That specialist would return delay and eligibility to a response agent.  
A policy specialist would supply cited sections using only a redacted question.  
The response agent would combine the evidence and send conflicting cases to a person.

