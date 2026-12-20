# Part D: Four retrieval strategies (offline fallback)

Indexed strings contain doc_id and policy text. Dense stand-in is TF-IDF cosine, not a sentence embedding. BM25 uses alphanumeric tokenisation, k1=1.2, b=0.75. RRF k=60, top ten per ranker. No cross-encoder is installed, so row d intentionally equals row c.

| expected   | TFIDF_cosine   | BM25   | RRF   | RRF_no_cross_encoder   |
|:-----------|:---------------|:-------|:------|:-----------------------|
| ZPOL-RF-01 | 8.0            | 8.0    | 8.0   | 8.0                    |
| ZPOL-RF-02 | 3.0            | 3.0    | 3.0   | 3.0                    |
| ZPOL-RF-03 | 3.0            | 1.0    | 2.0   | 2.0                    |
| ZPOL-DL-01 | 1.0            | 1.0    | 1.0   | 1.0                    |
| ZPOL-DL-02 | miss           | miss   | miss  | miss                   |
| ZPOL-PY-01 | 2.0            | 1.0    | 2.0   | 2.0                    |
| ZPOL-PY-02 | 2.0            | 1.0    | 1.0   | 1.0                    |
| ZPOL-AC-01 | 8.0            | miss   | 8.0   | 8.0                    |
| ZPOL-AC-02 | 1.0            | 1.0    | 1.0   | 1.0                    |
| ZPOL-QL-01 | miss           | miss   | miss  | miss                   |
| ZPOL-QL-02 | 2.0            | 2.0    | 2.0   | 2.0                    |
| ZPOL-PR-01 | 1.0            | 1.0    | 1.0   | 1.0                    |
| ZPOL-GC-04 | 1.0            | 1.0    | 1.0   | 1.0                    |
| ZPOL-RP-07 | 1.0            | 1.0    | 1.0   | 1.0                    |
| ZPOL-RP-09 | 2.0            | 2.0    | 2.0   | 2.0                    |
| ZPOL-PR-02 | 1.0            | 1.0    | 1.0   | 1.0                    |

## Hit@3 and MRR
| retriever            |   hit@3 |    MRR |
|:---------------------|--------:|-------:|
| TFIDF_cosine         |  0.7500 | 0.5573 |
| BM25                 |  0.7500 | 0.6536 |
| RRF                  |  0.7500 | 0.5990 |
| RRF_no_cross_encoder |  0.7500 | 0.5990 |

## Failure analysis
- ZPOL-RF-01: TF-IDF rank 8.0; BM25 rank 8.0; hybrid rank 8.0. Short paraphrases and missing exact lexical matches can cause vocabulary mismatch. An alias map or query rewriting may help.
- ZPOL-AC-01: TF-IDF rank 8.0; BM25 rank nan; hybrid rank 8.0. Short paraphrases and missing exact lexical matches can cause vocabulary mismatch. An alias map or query rewriting may help.
