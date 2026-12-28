# Transaction labeling

Predicts the category of a single card transaction, through a local HTTP API.

**Result:** 95.1% accuracy and 0.932 macro-F1 on the most recent 20% of transactions. On merchants never seen in
training, accuracy falls to about 80%: that is the main weakness.

## Quick start

Requires Python 3.12 or later. A trained model is included, so the API runs straight away.

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn labeling.api:app --port 8000
```

Or with Docker:

```bash
docker build -t labeling . && docker run --rm -p 8000:8000 labeling
```

Then send a transaction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"title": "CARREFOUR CITY", "amount_value": -23.40,
       "merchant_pan_entry_method": "CHIP_CONTACTLESS", "digitalization_type": "apple_pay",
       "status": "completed"}'
```

```json
{
  "minor_category": "supermarkets",
  "major_category": "groceries",
  "confidence": 0.9675,
  "source": "model",
  "model_version": "1.1.0"
}
```

Interactive documentation: <http://localhost:8000/docs>. Health check: `GET /health`.

| Field | Required | Notes |
|---|---|---|
| `title` | yes | Merchant label |
| `amount_value` | yes | Signed: negative for a payment |
| `merchant_pan_entry_method` | no | Send it when known: if it is missing or unknown, a title-only model answers. An unrealistic value can change the prediction (see [limits](#assumptions-and-limits)) |
| `digitalization_type`, `pfm_recurring_frequency`, `status` | no | |

Other dataset columns are accepted and ignored, so a full row can be posted as is. Invalid input returns a 422.

## Training

```bash
python -m labeling.train     # tests on the last 20%, refits on everything, saves the model
python -m labeling.compare   # cross-validates all candidate models
python -m labeling.robustness   # stress tests: hidden fields, rounded amounts
pytest
```

Results go to `reports/`, the model to `artifacts/model.joblib`. Seeds and dependency versions are fixed.

## Approach

The exploration is in [`notebooks/01_exploration.ipynb`](notebooks/01_exploration.ipynb). What it led to:

| Observation | Decision |
|---|---|
| 120 transactions appear twice, with the same `ref_id` | Deduplicate before splitting, to avoid leakage |
| Refund, `status = refunded` and positive amount always coincide | A rule, applied before the model |
| Each minor category has one major category | Predict the minor, look up the major: they cannot disagree |
| One merchant has many spellings (MC DONALD S, MCDONALD'S...) | Character n-grams of `title` |
| Titles made only of digits are nearly always ATMs | Mask digits instead of deleting them |
| Some amounts are absurd (a €399,180 burger) | Log of the absolute amount |
| Classes are imbalanced (2,341 supermarkets, 118 hairdressers) | Macro-F1 as the main metric |

**Model:** TF-IDF on character n-grams, plus amount, entry method, wallet and recurrence, into a logistic regression.
The preprocessing is saved inside the model, so training and serving share the same code. If the entry method is missing
or unknown, a second logistic regression that reads only the title answers instead.

**Left out:** `merchant_id`, `card_name` and time of day brought no consistent gain in early tests. Member name and
ID are personal data and should not drive the category.

## Results

### Choosing the model

5-fold cross-validation on the oldest 80%. *Random* folds measure mostly known merchants. *Grouped* folds put
all rows of a merchant in the same fold, so every merchant is new to the model.

| Model | Random: accuracy | Random: macro-F1 | Grouped: accuracy | Grouped: macro-F1 |
|---|---|---|---|---|
| Majority class | 0.294 | 0.041 | 0.294 | 0.041 |
| Merchant lookup | 0.905 | 0.871 | 0.294 | 0.041 |
| Linear, text only | 0.935 | 0.914 | 0.763 | 0.602 |
| Linear, text + context (alpha=1) | 0.925 | 0.896 | 0.833 | 0.698 |
| **Linear, text + context (alpha=0.1)** | **0.935** | **0.913** | **0.834** | **0.725** |
| Linear, text + context (alpha=0.01) | 0.929 | 0.906 | 0.762 | 0.603 |
| Gradient boosting, text + context (31 leaves) | 0.925 | 0.902 | 0.773 | 0.640 |
| Gradient boosting, text + context (7 leaves) | 0.929 | 0.904 | 0.783 | 0.656 |

- The shipped model scores almosy exactly like the bold line here, since every row has an entry method.
- A merchant lookup is a strong baseline, but useless on new merchants.
- Payment context does not change much for known merchants, and helps clearly on new ones.
- For comparison, a Gradient boosting (LightGBM, same features) model did worse than the linear model on both. Note that I only tried 
  two contrasting settings (one with detailed trees and one with simple trees), not a full search; so this is not proof that it cannot outperform the Linear model. 
  The Gradient boosting model is also slower to train.

### Robustness

Average scores can hide failures that are rare in the data, so I also altered the transactions on purpose
(`python -m labeling.robustness`, same folds as above):

| Transactions | Accuracy, random | Accuracy, grouped | Payments wrongly called ATM, grouped |
|---|---|---|---|
| Unchanged | 0.935 | 0.834 | 13 of 6,029 |
| Optional fields hidden | 0.935 | 0.763 | 11 of 6,029 |
| Amounts rounded to whole euros | 0.917 | 0.816 | 104 of 6,029 |

Two design choices come from these tests:

- **A whole-euro amount counts only when the chip was read.** Every withdrawal in the data is a whole number of euros, so
  without this condition the model can take a new merchant with a round amount for an ATM, however the card was read.
- **A title-only model answers when the entry method is missing or unknown.** Otherwise most withdrawals are missed.

**Remaining weakness:** a new merchant paid by chip with a whole-euro amount can still be taken for an ATM. All 104 cases
above are chip payments.

### Final test, on the last 20%

| | Accuracy | Macro-F1 |
|---|---|---|
| Merchant lookup | 0.925 | 0.889 |
| **Shipped model** | **0.951** (95% interval 0.940 to 0.961) | **0.932** |
| Shipped model, optional fields hidden | 0.953 | 0.937 |
| Known merchants only (1,500 rows) | 0.961 | |
| New merchants only (77 rows) | 0.766 | |

Refunds are excluded from all scores, because a rule that is always right would inflate them.

### Error analysis

- **Most errors look like label problems.** In 52 of the 77 errors, the model gave the merchant's usual label. About
  4% of rows of frequent merchants disagree with it (12 Intermarché rows are `restaurants`), so I expect a ceiling
  near 96% on known merchants. I kept these rows in the test set: removing them would flatter the score.
- **18 errors are new merchants**, often with names that say nothing ("MDX Lab").
- **`others_shopping` is the weakest class** (F1 0.76, from only 28 test rows). Its merchants have no spelling in common.
- **APPLE.COM/BILL is ambiguous**: mostly `multimedia`, sometimes `betting` or `others_shopping`, with nothing in the
  data to separate them well.
- **Confidence helps only up to a point:** accuracy is 96.5% above 0.7 and 96.7% above 0.9.

## Assumptions and limits

- **An unlikely payment method can outweigh a well-known name.** `NETFLIX.COM` at €23.40 is classified as `multimedia` with
  `CARD_ON_FILE` and wallet `none` (confidence 0.95), but as `others_shopping` with `CHIP_CONTACTLESS` and `apple_pay`
  (0.51). None of the 117 Netflix payments in the data is contactless, and only 2 of the 1,538 `multimedia` payments are.
  The low confidence is a useful signal here: such answers could be shown as "to be confirmed". When the payment method is
  not known, it is better to leave it out than to guess.
- `status` is known at prediction time. If not, the sign of the amount gives the same answer on this data.
- Refunds have no major category in the dataset, so the API returns `null`.
- The model was refit on all the data after the test, so the shipped version has not been scored itself.
- The final test is not perfectly blind: early exploration used the whole dataset, and the test was run on two versions of
  the model. The model comparison and later changes relied only on the oldest 80%.
- The data is synthetic and covers only three months (March to June 2026), so I could not check how the model performs in other seasons 
  or as merchants and habits change over time.

## What I would do next

1. **New merchants:** add the merchant category code (MCC) if available, then try pretrained embeddings, judged on the grouped folds.
2. **Labels:** review the rows that disagree with their merchant's usual label.
3. **Chip payments with round amounts:** more examples, or the merchant category code, to tell them from withdrawals.
4. **Production:** monitor the share of new merchants, the category mix and the confidence; collect customer
   corrections; retrain on a schedule and release only if the new model beats the current one.

## Layout

```
src/labeling/   config, data, rules, features, models, compare, robustness, train, predict, api
notebooks/      exploration
reports/        model comparison, robustness, test metrics and predictions
artifacts/      trained model
tests/          data and API tests
```
