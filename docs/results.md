# Benchmark: Market-1501 (single query)
Date: 25 Dec 2026
Model: OSNet-AIN x1.0, MSMT17-trained weights, no fine-tuning
Queries: 3368, gallery: 19732, device: CPU
Rank-1: 69.8%  Rank-5: 84.0%  Rank-10: 88.5%  mAP: 43.3%

## Cross-camera check (MEVA, one person, labelled by eye)
G420 #11 -> G339: correct track ranked 1st, score 0.565 (2nd: 0.553)
G339 #23 -> G420: correct track ranked 1st, score 0.565 (2nd: 0.552)
G420 #11 -> G299 (no match seen): top score 0.585
Conclusion: a single score threshold cannot separate these cases.

## Fine-tuning (Market-1501 training set, 30 epochs, Colab T4)
Market-1501 test   Rank-1 69.8 -> 93.7   mAP 43.3 -> 82.9
MEVA, one person, true match rank (both directions)
  original model:   1st and 1st
  fine-tuned model: 5th and 10th
Decision: the app keeps the original model.
