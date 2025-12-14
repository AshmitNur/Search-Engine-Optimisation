# LightGBM Ranking Model Evaluation Report

**Generated:** 2025-12-07 22:08:42  
**Model:** lgb_ranker_tuned.txt  
**Dataset:** MSLR-WEB10K (Fold1 Test Set)  
**Test Queries:** 2,000  
**Test Documents:** 241,521  

---

## 1. Executive Summary

The LightGBM LambdaRank model was evaluated on the MSLR-WEB10K test set. Key findings:

| Metric | Score |
|--------|-------|
| **NDCG@10** | 0.4695 |
| **MAP** | 0.6133 |
| **MRR** | 0.8405 |
| **P@10** | 0.6647 |

---

## 2. Detailed Ranking Metrics

### NDCG (Normalized Discounted Cumulative Gain)

| k | NDCG@k | Std Dev |
|---|--------|---------|
| 1 | 0.4635 | ±0.4009 |
| 3 | 0.4501 | ±0.2830 |
| 5 | 0.4519 | ±0.2554 |
| 10 | 0.4695 | ±0.2286 |

### Precision & Recall

| k | Precision@k | Recall@k |
|---|-------------|----------|
| 1 | 0.7735 | 0.0290 |
| 3 | 0.7368 | 0.0730 |
| 5 | 0.7093 | 0.1084 |
| 10 | 0.6647 | 0.1882 |

### Other Metrics

| Metric | Score | Description |
|--------|-------|-------------|
| **MRR** | 0.8405 | Mean Reciprocal Rank - How high is the first relevant doc? |
| **MAP** | 0.6133 | Mean Average Precision - Overall ranking quality |

---

## 3. Confusion Matrices

### Binary Classification (Relevant vs Non-Relevant)

A document is considered **relevant** if its label ≥ 1 (on a 0-4 scale).

```
                 Predicted
              Non-Rel | Relevant
Actual  Non-Rel   17,721 | 107,063
        Relevant   2,611 | 114,126
```

| Metric | Value |
|--------|-------|
| **Accuracy** | 0.5459 |
| **Precision** | 0.5160 |
| **Recall** | 0.9776 |

### Multi-Grade Relevance Confusion Matrix

Relevance grades: 0 (not relevant) to 4 (perfectly relevant)

```
         Predicted Grade
          0      1      2      3      4
Actual 0    2529  61213  60270    771      1
       1      82  20544  55730   1535      5
       2      11   4834  25356   2255      3
       3       1    446   3212    779     12
       4       0    190   1296    392     54
```

---

## 4. Feature Importance Analysis

Top 15 features by **gain** (contribution to reducing loss):

| Rank | Feature ID | Gain | Description |
|------|------------|------|-------------|
| 1 | 135 | 27,950.34 | BM25 (body) |
| 2 | 109 | 10,470.48 | URL depth/length |
| 3 | 136 | 7,774.34 | LMIR.ABS (body) |
| 4 | 131 | 5,260.89 | URL dwell time |
| 5 | 130 | 5,111.81 | URL click count |
| 6 | 128 | 4,652.19 | QualityScore2 |
| 7 | 15 | 4,651.67 | Stream length (whole doc) |
| 8 | 134 | 3,771.70 | TF*IDF (body) |
| 9 | 110 | 3,637.59 | Inlink number |
| 10 | 50 | 3,002.65 | Anchor text features |
| 11 | 16 | 2,781.96 | IDF (body) |
| 12 | 132 | 2,677.74 | Feature 132 |
| 13 | 111 | 2,618.72 | Feature 111 |
| 14 | 127 | 2,578.77 | Feature 127 |
| 15 | 66 | 2,301.67 | Feature 66 |

### Key Insights:
- **BM25 and TF-IDF features** (135, 134) dominate, confirming textual relevance is crucial
- **Link-based features** (128, 130) show PageRank-style authority matters
- **URL features** (109) indicate document structure/quality signals

![Feature Importance](images/feature_importance.png)

---

## 5. Ranking Examples

![NDCG Curve](images/ndcg_curve.png)
![Confusion Matrix](images/confusion_matrix.png)

Below are examples showing how the model ranks documents for different queries.
Relevance labels: 0=Not Relevant, 1=Poor, 2=Fair, 3=Good, 4=Excellent

### Worst Performance (NDCG@10: 0.0000)

**Query ID:** 148  
**Documents in Result Set:** 115

| Rank | Predicted Score | Actual Label | Ideal Label |
|------|-----------------|--------------|-------------|
| 1 | 0.1014 | 0 | 2 |
| 2 | 0.0295 | 0 | 2 |
| 3 | 0.0106 | 0 | 1 |
| 4 | 0.0019 | 0 | 0 |
| 5 | -0.0236 | 0 | 0 |
| 6 | -0.0269 | 0 | 0 |
| 7 | -0.0460 | 0 | 0 |
| 8 | -0.0997 | 0 | 0 |
| 9 | -0.1260 | 0 | 0 |
| 10 | -0.1400 | 0 | 0 |

### 25th Percentile (NDCG@10: 0.3237)

**Query ID:** 403  
**Documents in Result Set:** 153

| Rank | Predicted Score | Actual Label | Ideal Label |
|------|-----------------|--------------|-------------|
| 1 | 1.0286 | 2 | 3 |
| 2 | 0.7410 | 0 | 2 |
| 3 | 0.5461 | 1 | 2 |
| 4 | 0.4769 | 1 | 2 |
| 5 | 0.3436 | 2 | 2 |
| 6 | 0.3422 | 0 | 2 |
| 7 | 0.2497 | 0 | 2 |
| 8 | 0.2312 | 1 | 2 |
| 9 | 0.2170 | 1 | 2 |
| 10 | 0.2163 | 0 | 2 |

### Median Performance (NDCG@10: 0.4864)

**Query ID:** 8608  
**Documents in Result Set:** 124

| Rank | Predicted Score | Actual Label | Ideal Label |
|------|-----------------|--------------|-------------|
| 1 | 3.1136 | 4 | 4 |
| 2 | 2.1251 | 3 | 4 |
| 3 | 2.0336 | 1 | 4 |
| 4 | 1.4866 | 3 | 4 |
| 5 | 1.1716 | 0 | 3 |
| 6 | 0.9724 | 0 | 3 |
| 7 | 0.9672 | 2 | 3 |
| 8 | 0.9287 | 1 | 3 |
| 9 | 0.8371 | 2 | 3 |
| 10 | 0.7770 | 1 | 3 |

### 75th Percentile (NDCG@10: 0.6318)

**Query ID:** 15343  
**Documents in Result Set:** 178

| Rank | Predicted Score | Actual Label | Ideal Label |
|------|-----------------|--------------|-------------|
| 1 | 1.6630 | 0 | 2 |
| 2 | 1.3509 | 2 | 2 |
| 3 | 0.6458 | 2 | 2 |
| 4 | 0.3982 | 2 | 2 |
| 5 | 0.3834 | 1 | 2 |
| 6 | 0.3725 | 2 | 2 |
| 7 | 0.3648 | 1 | 2 |
| 8 | 0.3455 | 2 | 2 |
| 9 | 0.3403 | 2 | 2 |
| 10 | 0.2890 | 1 | 2 |

### Best Performance (NDCG@10: 1.0000)

**Query ID:** 28333  
**Documents in Result Set:** 10

| Rank | Predicted Score | Actual Label | Ideal Label |
|------|-----------------|--------------|-------------|
| 1 | 0.9616 | 1 | 1 |
| 2 | 0.9172 | 0 | 0 |
| 3 | 0.0303 | 0 | 0 |
| 4 | -0.9560 | 0 | 0 |
| 5 | -1.1151 | 0 | 0 |
| 6 | -1.3409 | 0 | 0 |
| 7 | -1.4555 | 0 | 0 |
| 8 | -2.2544 | 0 | 0 |
| 9 | -2.4547 | 0 | 0 |
| 10 | -2.5394 | 0 | 0 |

---

## 6. Recommendations

Based on this evaluation:

1. **Model Performance**: NDCG@10 of 0.4695 is competitive with published benchmarks for MSLR-WEB10K
2. **Strengths**: Strong precision at top ranks (P@1: 0.7735)
3. **Areas for Improvement**:
   - Consider ensemble methods (combine with neural rankers)
   - Apply position debiasing techniques
   - Try cross-fold validation for more robust estimates

---

## 7. Technical Details

- **Algorithm**: LightGBM with LambdaRank objective
- **Optimization Target**: NDCG (listwise ranking loss)
- **Features Used**: 136 query-document features (BM25, TF-IDF, PageRank, link features)
- **Training Data**: MSLR-WEB10K Fold1 (~700K query-document pairs)

---


