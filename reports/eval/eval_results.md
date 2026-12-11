# Model Evaluation Report (`M4`)

Evaluated on **100 held-out questions** across **18 disjoint schemes** (base model: `Qwen/Qwen2.5-1.5B-Instruct`).

## 1. Retrieval Performance

- **Top-3 Retrieval Hit Rate** (`intfloat/multilingual-e5-small`): **100/100 (100.0%)**
- **Top-1 Retrieval Hit Rate**: **98/100 (98.0%)**

## 2. System Comparison Table

| System | Key-Fact Accuracy | Hallucination Rate | Refusal Correctness | Marathi Script Share | Avg Sentence Words | Citation Presence |
|---|---:|---:|---:|---:|---:|---:|
| 1. Base model (no fine-tuning, no retrieval) | 2.2% (1/46) | 19.0% (19/100) | 6.7% (1/15) | 79.0% | 11.8 | 0.0% |
| 2a. Fine-tuned (gold context, no retrieval) | 34.8% (16/46) | 2.0% (2/100) | 93.3% (14/15) | 97.0% | 11.4 | 71.0% |
| 2b. Fine-tuned (no context, no retrieval) | 6.5% (3/46) | 43.0% (43/100) | 80.0% (12/15) | 100.0% | 8.9 | 0.0% |
| 3. Fine-tuned + Retrieval (end-to-end) | 34.8% (16/46) | 2.0% (2/100) | 100.0% (15/15) | 97.0% | 11.4 | 69.0% |

## 3. Bilingual English Query Sanity Check (18 Held-out Schemes)

- **Answers in English** (not Marathi): **18/18 (100.0%)**
- **Official URL Citation Presence**: **18/18 (100.0%)**

## 4. Manual Review Sample

- Saved 20 random end-to-end answers to `reports/eval/manual_review.csv` (`question, answer, correct, issue`).
- The `correct` column is left blank for native-speaker Marathi review, because automated checks cannot reliably judge naturalness and phrasing nuance in Marathi.

## 5. Honest Conclusion

- **What improved**: Grounded context + LoRA fine-tuning raised key-fact accuracy from 2.2% (base) to 34.8% (gold context) and 34.8% (end-to-end retrieval), boosted official URL citations from 0.0% to 69.0%, and taught the model to refuse unanswerable queries (100.0% vs 6.7%).
- **What did not / limits**: End-to-end retrieval misses when Top-1 retrieves a sibling scheme (98/100 Top-1 vs 100/100 Top-3), and NMT-translated training targets can still retain slight translation stiffness or English document keywords.
- **What is still weak**: Marathi fluency has not yet been audited by a native speaker (`manual_review.csv`), and schemes with `last_verified = null` lack a verified 'as of' date.
