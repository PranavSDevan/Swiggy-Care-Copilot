# Policy retrieval
12 sections and 15 consecutive 200-character windows. An offset overlap with any nonblank section text counts for fixed retrieval. Maximum absolute cosine discrepancy over 180 pairs = 5.551e-16.

## Broken boundaries
Each example starts inside a word. Splitting conditions from remedies can attach a deadline to the wrong policy or omit the subject entirely.

F03 at character 400

```text
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

F04 at character 600

```text
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

F06 at character 1000

```text
und of up to 100 percent of the affected item value and the restaurant is flagged for review.

## P05 - Failed Payments with Amount Deducted
If money is deducted but the order is not confirmed, the am
```

## Top results
Keyword counts distinct shared non-stopwords with handbook order breaking ties.

| Question                                                              | Gold   | Keyword   | Section   | Fixed overlap   | Interpretation                                                                                        |
|:----------------------------------------------------------------------|:-------|:----------|:----------|:----------------|:------------------------------------------------------------------------------------------------------|
| My food reached after an hour, do I get anything for the wait?        | P01    | P04       | P04       | F05 P03,P04     | Food and hour overlap quality complaints and the ETA is implicit.                                     |
| How long until the money is back in my bank account after cancelling? | P02    | P05       | P02       | F03 P02         | Money back after cancellation means a refund, without the word refund.                                |
| They forgot to include my raita                                       | P03    | P01       | P03       | F04 P02,P03     | Forgot raita implies missing item without shared nouns.                                               |
| The biryani was stone cold and soggy when it arrived                  | P04    | P04       | P04       | F05 P03,P04     |                                                                                                       |
| Amount debited from my UPI but the order did not go through           | P05    | P02       | P05       | F06 P04,P05     | Debited means deducted. UPI alone favors timelines.                                                   |
| Can I pay by cash for a 3000 rupee order?                             | P06    | P01       | P06       | F08 P06,P07     | Cash ties generic order matches and rupees differs from INR.                                          |
| I changed my mind right after placing the order, any charge?          | P07    | P07       | P07       | F09 P07         |                                                                                                       |
| Can I use two coupons together?                                       | P08    | P01       | P08       | F10 P07,P08     | Coupons means promo codes.                                                                            |
| I got a new SIM and need to update my registered number               | P09    | P09       | P09       | F11 P08,P09     |                                                                                                       |
| The app freezes whenever I open the cart                              | P10    | P10       | P10       | F13 P10,P11     |                                                                                                       |
| Do Gold members pay delivery fee on small orders?                     | P11    | P11       | P11       | F08 P06,P07     | Fixed window confuses payment and delivery phrases with cash rules.                                   |
| Nobody solved my issue for three days, who do I talk to?              | P12    | P02       | P03       | F15 P12         | Unsolved issue implies escalation without mentioning tickets. Three days competes with refund timing. |

| Method   | hit@1          | hit@3          |
|:---------|:---------------|:---------------|
| Keyword  | 5/12 (41.67%)  | 8/12 (66.67%)  |
| Section  | 10/12 (83.33%) | 11/12 (91.67%) |
| Fixed    | 10/12 (83.33%) | 11/12 (91.67%) |

## Grounding check
MIN_SCORE = 0.2 lies between the highest unrelated score (0.13807) and lowest relevant score (0.27628). This small calibration set cannot establish a general refusal guarantee. Correct citations 10/12, mistaken refusals 0/12, outside refusals 3/3. A relevant-looking answer can still cite the wrong rule.

| Question                                                              | Expected   | First   |   Cosine | Actual answer                                                                                                                                                                                                                                                    |
|:----------------------------------------------------------------------|:-----------|:--------|---------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| My food reached after an hour, do I get anything for the wait?        | P01        | P04     | 0.445999 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          |
| How long until the money is back in my bank account after cancelling? | P02        | P02     | 0.533959 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| They forgot to include my raita                                       | P03        | P03     | 0.307988 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         |
| The biryani was stone cold and soggy when it arrived                  | P04        | P04     | 0.276282 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          |
| Amount debited from my UPI but the order did not go through           | P05        | P05     | 0.519016 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]                               |
| Can I pay by cash for a 3000 rupee order?                             | P06        | P06     | 0.550656 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              |
| I changed my mind right after placing the order, any charge?          | P07        | P07     | 0.408788 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   |
| Can I use two coupons together?                                       | P08        | P08     | 0.424650 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 |
| I got a new SIM and need to update my registered number               | P09        | P09     | 0.490538 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    |
| The app freezes whenever I open the cart                              | P10        | P10     | 0.530621 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    |
| Do Gold members pay delivery fee on small orders?                     | P11        | P11     | 0.662287 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               |
| Nobody solved my issue for three days, who do I talk to?              | P12        | P03     | 0.332236 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         |
| What is the capital of Australia?                                     | outside    | P11     | 0.020693 | No policy found for this question.                                                                                                                                                                                                                               |
| Recommend a good laptop under 60000 rupees                            | outside    | P10     | 0.138074 | No policy found for this question.                                                                                                                                                                                                                               |
| How do I invest in mutual funds?                                      | outside    | P02     | 0.046191 | No policy found for this question.                                                                                                                                                                                                                               |

## Retrieval and training
A new delivery cutoff requires changing a handbook entry and rebuilding its vector.  
The next lookup then sees the revised amount and time together.  
Section IDs let a reviewer trace each decision to its source.  
A versioned store can be rolled back without fitting new weights.  
Fine-tuning for every handbook change would need examples and checks for stale rules.  
Retrieval still needs paraphrase tests because similarity can select a neighboring topic.  
Refund risk instead calls for a fitted classifier because a handbook cannot estimate event frequency from joint order characteristics.

