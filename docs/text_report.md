# Ticket routing
## Cleaning
| ticket_id   | ticket_text                                                                           | clean                                                                             | stems                                              |
|:------------|:--------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:---------------------------------------------------|
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint              |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                   | got paneer instead of chicken wrong item delivered this is urgent                 | got paneer instead chicken wrong item deliv urgent |
| T0439       | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                     | card was charged and the app says payment pending this is urgent                  | card charg app say payment pend urgent             |
| T0261       | incomplete order delivered, the raita is absent https://help.example.com/t/6474       | incomplete order delivered the raita is absent                                    | incomplet order deliv raita absent                 |
| T0033       | order delayed by almost an hour, nobody is updating me, thanks                        | order delayed by almost an hour nobody is updating me thanks                      | order delay hour updat thank                       |

Porter stemming merges useful variants cheaply without a part-of-speech model. Examples from the corpus (stem versus dictionary lemma) include delivery → deliveri versus delivery, quality → qualiti versus quality and arrived → arriv versus arrive. Stems can lose readability so the semantic model keeps unstemmed words.

## Representation
Exploration uses all tickets. Supervised vectorization is refitted on training text only.

- CountVectorizer vocabulary 170, shape (900, 170), zeros 96.12549%.

- TfidfVectorizer vocabulary 170, shape (900, 170), zeros 96.12549%.

Manual weights use natural logs without smoothing or vector normalization. Ticket T0545 reads “I was promised a refund but nothing has come back to my account, very disappointed!!!”. Processed terms are `promis refund come account disappoint`. For refund, TF = 1/5, IDF = ln(900/129) = 1.9425824. Product = 0.3885165.

| term       |    weight |
|:-----------|----------:|
| come       | 0.7167038 |
| promis     | 0.5626821 |
| account    | 0.5225480 |
| disappoint | 0.5079430 |
| refund     | 0.3885165 |

## Balance
| category              |   count |
|:----------------------|--------:|
| refund_status         |     150 |
| wrong_or_missing_item |     150 |
| payment_failure       |     150 |
| late_delivery         |     150 |
| app_or_account        |     150 |
| food_quality          |     150 |

## TF-IDF logistic regression
|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |     0.90323 |  0.93333 |    0.91803 |  30.00000 |
| food_quality          |     1.00000 |  0.93333 |    0.96552 |  30.00000 |
| late_delivery         |     0.93548 |  0.96667 |    0.95082 |  30.00000 |
| payment_failure       |     0.93750 |  1.00000 |    0.96774 |  30.00000 |
| refund_status         |     1.00000 |  0.90000 |    0.94737 |  30.00000 |
| wrong_or_missing_item |     0.93548 |  0.96667 |    0.95082 |  30.00000 |
| macro avg             |     0.95195 |  0.95000 |    0.95005 | 180.00000 |

Actual rows, predicted columns

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                1 |             28 |               0 |                 0 |               0 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |
## MiniLM and MLP
384 → 64 → ReLU → dropout (30%) → 6 raw logits. Dropout discourages reliance on a few hidden units in this small sample. Full-batch Adam with learning rate 0.003, integer targets and cross-entropy.

|      epoch |     loss |
|-----------:|---------:|
|  10.000000 | 1.549721 |
|  20.000000 | 1.113204 |
|  30.000000 | 0.664219 |
|  40.000000 | 0.364626 |
|  50.000000 | 0.245346 |
|  60.000000 | 0.184850 |
|  70.000000 | 0.137385 |
|  80.000000 | 0.115613 |
|  90.000000 | 0.100159 |
| 100.000000 | 0.081552 |

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |     0.93750 |  1.00000 |    0.96774 |  30.00000 |
| food_quality          |     1.00000 |  0.96667 |    0.98305 |  30.00000 |
| late_delivery         |     1.00000 |  0.96667 |    0.98305 |  30.00000 |
| payment_failure       |     1.00000 |  1.00000 |    1.00000 |  30.00000 |
| refund_status         |     0.96552 |  0.93333 |    0.94915 |  30.00000 |
| wrong_or_missing_item |     0.96774 |  1.00000 |    0.98361 |  30.00000 |
| macro avg             |     0.97846 |  0.97778 |    0.97777 | 180.00000 |

Actual rows, predicted columns

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               30 |              0 |               0 |                 0 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              28 |                       1 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

Loss goes from 1.54972 at epoch 10 to 0.08155 at epoch 100, showing the network fits these labels. Evaluation-mode training macro-F1 0.98891 versus test 0.97777 gives a gap of 0.01114, which can understate overfitting because templates recur across splits.

## Comparison
|                       |   TF-IDF |     MLP |
|:----------------------|---------:|--------:|
| app_or_account        |  0.91803 | 0.96774 |
| food_quality          |  0.96552 | 0.98305 |
| late_delivery         |  0.95082 | 0.98305 |
| payment_failure       |  0.96774 | 1.00000 |
| refund_status         |  0.94737 | 0.94915 |
| wrong_or_missing_item |  0.95082 | 0.98361 |
| macro avg             |  0.95005 | 0.97777 |

## Distinct errors, strongest model first
| model   | ID    | message                                                                                                                                                      | actual                | predicted             | likely cause                                               |
|:--------|:------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:-----------------------------------------------------------|
| MLP     | T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | Secondary clause shifts the topic to wrong_or_missing_item |
| MLP     | T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | Secondary clause shifts the topic to app_or_account        |
| MLP     | T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality          | refund_status         | Secondary clause shifts the topic to refund_status         |
| MLP     | T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery         | app_or_account        | Secondary clause shifts the topic to app_or_account        |
| TF-IDF  | T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | Secondary clause shifts the topic to payment_failure       |
| TF-IDF  | T0177 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | Secondary clause shifts the topic to late_delivery         |
| TF-IDF  | T0744 | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART                                                          | food_quality          | app_or_account        | Secondary clause shifts the topic to app_or_account        |
| TF-IDF  | T0836 | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck                                        | app_or_account        | late_delivery         | Secondary clause shifts the topic to late_delivery         |

Use the MLP for routing because it has higher macro-F1 on this test set. This permitted test-based choice biases the reported performance of the selected router. Validate on independent, non-templated messages before use.
