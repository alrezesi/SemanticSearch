# Model comparison

- Documents: 120
- Labelled queries: 22
- k: 5
- Same documents, queries and gold labels for every row.

## Aggregate

| Model | Dim | Doc encode (s) | Query embed (ms, median) | Query total (ms, median) | Recall@5 | MRR@5 | Hits |
|---|---|---|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 4.663 | 23.485 | 23.6 | 0.9318 | 0.8447 | 22/22 |
| `sentence-transformers/all-mpnet-base-v2` | 768 | 30.742 | 110.418 | 110.571 | 0.9318 | 0.8674 | 22/22 |
| `sentence-transformers/multi-qa-mpnet-base-dot-v1` | 768 | 32.554 | 132.747 | 132.909 | 0.9318 | 0.7803 | 22/22 |
| keyword baseline | - | - | - | - | 0.6818 | 0.5750 | 18/22 |

## Rank of the first expected document per query

Lower is better, `miss` means no expected document in the top 5.

| # | Query | all-MiniLM-L6-v2 | all-mpnet-base-v2 | multi-qa-mpnet-base-dot-v1 |
|---|---|---|---|---|
| q01 | how do I change the password on my account | 1 | 1 | 1 |
| q02 | I am not receiving the text message with my login code | 2 | 1 | 4 |
| q03 | I want to move my shop to a bigger package with more orders | 2 | 3 | 1 |
| q04 | a shopper changed her mind and wants her money back | 1 | 1 | 1 |
| q05 | how can a customer buy an item that is currently sold out | 1 | 1 | 1 |
| q06 | upload a spreadsheet with hundreds of products at once | 1 | 1 | 1 |
| q07 | the customer paid but the order never appeared in the dashboard | 2 | 1 | 2 |
| q08 | make a promo code that only works once | 1 | 1 | 1 |
| q09 | download last month's orders as an excel file | 1 | 1 | 1 |
| q10 | link my store with Instagram shopping | 1 | 1 | 1 |
| q11 | change the font and colours of my shop | 1 | 1 | 2 |
| q12 | point my own web address at the store | 3 | 4 | 3 |
| q13 | my login is blocked after several wrong attempts | 1 | 1 | 1 |
| q14 | where does the traffic on my website come from | 2 | 1 | 1 |
| q15 | how much will delivery cost for a heavy parcel | 1 | 2 | 3 |
| q16 | the parcel still has not arrived, where do I check | 1 | 1 | 1 |
| q17 | I need a proper invoice that shows our company tax number | 1 | 1 | 1 |
| q18 | when can I call a human about a problem | 1 | 2 | 2 |
| q19 | add a colleague who can only read the orders | 1 | 1 | 4 |
| q20 | keep a copy of all shop data in case something breaks | 4 | 1 | 1 |
| q21 | SKU-1024 needs a different code | 1 | 2 | 2 |
| q22 | ERR_GATEWAY_TIMEOUT keeps appearing at checkout | 1 | 1 | 1 |

## Misses per model

- `sentence-transformers/all-MiniLM-L6-v2`: none
- `sentence-transformers/all-mpnet-base-v2`: none
- `sentence-transformers/multi-qa-mpnet-base-dot-v1`: none
