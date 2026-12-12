# Evaluation report

- Model: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- Documents: 120
- Labelled queries: 22
- k: 5
- Document encoding: 4.66 s (loaded from cache)
- Query embedding: 25.147 ms median
- Vector comparison: 0.119 ms median
- Total query latency: 25.261 ms median

## Summary

| System | Recall@5 | MRR@5 | Queries with a hit |
|---|---|---|---|
| Semantic (all-MiniLM-L6-v2) | 0.9318 | 0.8447 | 22/22 |
| Keyword baseline | 0.6818 | 0.5750 | 18/22 |

Semantic ranked better on 11 queries, keyword search on 0.

## Per query results

| # | Query | Expected | Top 5 results (score) | First relevant | Recall@5 | RR@5 |
|---|---|---|---|---|---|---|
| q01 | how do I change the password on my account | doc_001 | doc_001 (0.719) ; doc_009 (0.418) ; doc_002 (0.392) ; doc_012 (0.338) ; doc_057 (0.334) | 1 | 1.00 | 1.00 |
| q02 | I am not receiving the text message with my login code | doc_004 | doc_002 (0.427) ; doc_004 (0.419) ; doc_001 (0.392) ; doc_012 (0.385) ; doc_088 (0.340) | 2 | 1.00 | 0.50 |
| q03 | I want to move my shop to a bigger package with more orders | doc_013, doc_023 | doc_014 (0.553) ; doc_013 (0.510) ; doc_023 (0.462) ; doc_025 (0.390) ; doc_086 (0.376) | 2 | 1.00 | 0.50 |
| q04 | a shopper changed her mind and wants her money back | doc_027, doc_056 | doc_056 (0.497) ; doc_027 (0.404) ; doc_052 (0.399) ; doc_050 (0.379) ; doc_071 (0.374) | 1 | 1.00 | 1.00 |
| q05 | how can a customer buy an item that is currently sold out | doc_045 | doc_045 (0.515) ; doc_090 (0.509) ; doc_027 (0.489) ; doc_048 (0.458) ; doc_091 (0.456) | 1 | 1.00 | 1.00 |
| q06 | upload a spreadsheet with hundreds of products at once | doc_040 | doc_040 (0.674) ; doc_074 (0.389) ; doc_120 (0.304) ; doc_043 (0.267) ; doc_086 (0.264) | 1 | 1.00 | 1.00 |
| q07 | the customer paid but the order never appeared in the dashboard | doc_050, doc_059 | doc_054 (0.588) ; doc_050 (0.518) ; doc_109 (0.511) ; doc_035 (0.458) ; doc_086 (0.427) | 2 | 0.50 | 0.50 |
| q08 | make a promo code that only works once | doc_062 | doc_062 (0.604) ; doc_061 (0.532) ; doc_071 (0.531) ; doc_067 (0.516) ; doc_070 (0.504) | 1 | 1.00 | 1.00 |
| q09 | download last month's orders as an excel file | doc_074, doc_073 | doc_074 (0.706) ; doc_083 (0.425) ; doc_120 (0.414) ; doc_040 (0.378) ; doc_086 (0.348) | 1 | 0.50 | 1.00 |
| q10 | link my store with Instagram shopping | doc_085 | doc_085 (0.738) ; doc_090 (0.458) ; doc_107 (0.382) ; doc_087 (0.367) ; doc_086 (0.362) | 1 | 1.00 | 1.00 |
| q11 | change the font and colours of my shop | doc_104 | doc_104 (0.684) ; doc_097 (0.414) ; doc_038 (0.399) ; doc_107 (0.388) ; doc_052 (0.325) | 1 | 1.00 | 1.00 |
| q12 | point my own web address at the store | doc_101 | doc_090 (0.475) ; doc_069 (0.457) ; doc_101 (0.430) ; doc_025 (0.409) ; doc_107 (0.401) | 3 | 1.00 | 0.33 |
| q13 | my login is blocked after several wrong attempts | doc_009 | doc_009 (0.710) ; doc_002 (0.463) ; doc_001 (0.442) ; doc_096 (0.357) ; doc_050 (0.354) | 1 | 1.00 | 1.00 |
| q14 | where does the traffic on my website come from | doc_075 | doc_087 (0.356) ; doc_075 (0.324) ; doc_076 (0.283) ; doc_105 (0.272) ; doc_064 (0.272) | 2 | 1.00 | 0.50 |
| q15 | how much will delivery cost for a heavy parcel | doc_028, doc_047 | doc_028 (0.468) ; doc_031 (0.436) ; doc_063 (0.411) ; doc_032 (0.406) ; doc_035 (0.385) | 1 | 0.50 | 1.00 |
| q16 | the parcel still has not arrived, where do I check | doc_029, doc_035 | doc_035 (0.717) ; doc_036 (0.508) ; doc_027 (0.470) ; doc_029 (0.460) ; doc_109 (0.439) | 1 | 1.00 | 1.00 |
| q17 | I need a proper invoice that shows our company tax number | doc_015, doc_020 | doc_015 (0.658) ; doc_020 (0.637) ; doc_089 (0.332) ; doc_016 (0.312) ; doc_094 (0.257) | 1 | 1.00 | 1.00 |
| q18 | when can I call a human about a problem | doc_110, doc_111 | doc_111 (0.270) ; doc_110 (0.249) ; doc_112 (0.216) ; doc_036 (0.209) ; doc_109 (0.194) | 1 | 1.00 | 1.00 |
| q19 | add a colleague who can only read the orders | doc_010, doc_007 | doc_007 (0.467) ; doc_026 (0.351) ; doc_092 (0.340) ; doc_086 (0.316) ; doc_010 (0.316) | 1 | 1.00 | 1.00 |
| q20 | keep a copy of all shop data in case something breaks | doc_120 | doc_048 (0.447) ; doc_069 (0.419) ; doc_078 (0.408) ; doc_120 (0.398) ; doc_040 (0.373) | 4 | 1.00 | 0.25 |
| q21 | SKU-1024 needs a different code | doc_046 | doc_046 (0.457) ; doc_066 (0.275) ; doc_012 (0.200) ; doc_004 (0.187) ; doc_058 (0.163) | 1 | 1.00 | 1.00 |
| q22 | ERR_GATEWAY_TIMEOUT keeps appearing at checkout | doc_054 | doc_054 (0.666) ; doc_096 (0.373) ; doc_050 (0.325) ; doc_110 (0.316) ; doc_115 (0.298) | 1 | 1.00 | 1.00 |

## Misses

- none: every query found at least one expected document in the top five.

## Keyword baseline detail

| # | Query | Expected | First relevant | Recall@5 | RR@5 |
|---|---|---|---|---|---|
| q01 | how do I change the password on my account | doc_001 | 2 | 1.00 | 0.50 |
| q02 | I am not receiving the text message with my login code | doc_004 | miss | 0.00 | 0.00 |
| q03 | I want to move my shop to a bigger package with more orders | doc_013, doc_023 | 5 | 0.50 | 0.20 |
| q04 | a shopper changed her mind and wants her money back | doc_027, doc_056 | 1 | 1.00 | 1.00 |
| q05 | how can a customer buy an item that is currently sold out | doc_045 | miss | 0.00 | 0.00 |
| q06 | upload a spreadsheet with hundreds of products at once | doc_040 | 1 | 1.00 | 1.00 |
| q07 | the customer paid but the order never appeared in the dashboard | doc_050, doc_059 | miss | 0.00 | 0.00 |
| q08 | make a promo code that only works once | doc_062 | 3 | 1.00 | 0.33 |
| q09 | download last month's orders as an excel file | doc_074, doc_073 | 1 | 0.50 | 1.00 |
| q10 | link my store with Instagram shopping | doc_085 | 1 | 1.00 | 1.00 |
| q11 | change the font and colours of my shop | doc_104 | 1 | 1.00 | 1.00 |
| q12 | point my own web address at the store | doc_101 | miss | 0.00 | 0.00 |
| q13 | my login is blocked after several wrong attempts | doc_009 | 1 | 1.00 | 1.00 |
| q14 | where does the traffic on my website come from | doc_075 | 2 | 1.00 | 0.50 |
| q15 | how much will delivery cost for a heavy parcel | doc_028, doc_047 | 4 | 0.50 | 0.25 |
| q16 | the parcel still has not arrived, where do I check | doc_029, doc_035 | 3 | 0.50 | 0.33 |
| q17 | I need a proper invoice that shows our company tax number | doc_015, doc_020 | 1 | 1.00 | 1.00 |
| q18 | when can I call a human about a problem | doc_110, doc_111 | 3 | 0.50 | 0.33 |
| q19 | add a colleague who can only read the orders | doc_010, doc_007 | 1 | 0.50 | 1.00 |
| q20 | keep a copy of all shop data in case something breaks | doc_120 | 5 | 1.00 | 0.20 |
| q21 | SKU-1024 needs a different code | doc_046 | 1 | 1.00 | 1.00 |
| q22 | ERR_GATEWAY_TIMEOUT keeps appearing at checkout | doc_054 | 1 | 1.00 | 1.00 |
