# Training & Evaluation Data Report (`M2`)

## 1. Resolution of the 113-Scheme Count Issue

The earlier observation that 4,702 input rows turned into 113 schemes has been **resolved**:
- `data/merged/schemes.jsonl` actually contains **4,536 unique schemes** across 5 scheme sources.
- The number **113** was only the subset of schemes kept *from `indian_government_schemes.csv` (`indian_government_schemes_enriched`)* after deduplication, because 4,682 of its 4,702 rows duplicated schemes already present with fuller details (including `how_to_apply` steps) in `indian-government-schemes-2025` (4,223 kept) and `MyScheme India 4670` (91 kept).
- All URLs from merged duplicates were preserved in `source_urls`, so no schemes were lost.

## 2. Translation & Unverified QA Policy

- **Marathi Translator Used**: `facebook/nllb-200-distilled-600M` (`eng_Latn` → `mar_Deva`, offline local NMT; IndicTrans2 was blocked by gated HF access without an `HF_TOKEN`).
- **Unverified QA Handling**: `data/merged/qa_pairs.jsonl` facts are treated as **unverified**. Only QA pairs with `source_fact_check == "matched"` against a scheme record were eligible (added 20 matched Indic pairs).

## 3. Dataset Sizes & Breakdowns

- **Training examples (`data/train/train.jsonl`)**: **1390** (from 220 training schemes)
- **Held-out eval examples (`data/eval/eval.jsonl`)**: **100** (from **18** disjoint held-out schemes)
- **Flagged examples with numbers outside scheme record**: Training = **43**, Eval = **4**

### Training Examples by Question Type

| Question Type | Count |
|---|---:|
| `benefits` | 185 |
| `documents` | 177 |
| `eligibility` | 186 |
| `en_benefits` | 45 |
| `en_documents` | 45 |
| `en_eligibility` | 45 |
| `en_how_to_apply` | 45 |
| `en_unanswerable` | 45 |
| `en_what_is` | 45 |
| `how_to_apply` | 172 |
| `unanswerable` | 220 |
| `verified_qa` | 20 |
| `what_is` | 160 |

### Training Examples by Source

| Source | Count |
|---|---:|
| `original` | 20 |
| `synthetic` | 493 |
| `translated` | 877 |

### Held-out Eval Examples by Question Type

| Question Type | Count |
|---|---:|
| `benefits` | 17 |
| `documents` | 15 |
| `eligibility` | 17 |
| `how_to_apply` | 18 |
| `unanswerable` | 15 |
| `what_is` | 18 |

## 4. Held-out Scheme IDs (18 schemes, zero overlap with training)

- `s25-cuy` — Coir Udyami Yojana (`central` / `Central`)
- `s25-aogusysdsacrd` — Ayush Oushadhi Gunvatta evam Uttpadan Samvardhan Yojana (AOGUSY): Support for Development of Standards and Accreditation/Certification of Ayush Products and Materials in Collaboration With BIS, QCI and Other Relevant Scientific Institutions and Industrial R&D Centres (`central` / `Central`)
- `s25-lbssf-els` — Loan Based Schemes For Safai Karamchari - Education Loan (`central` / `Central`)
- `s25-iaris` — Indian Agricultural Research Institute - Scholarship (`central` / `Central`)
- `s25-kcc` — Kisan Credit Card (`central` / `Central`)
- `s25-jrfrafn` — Junior Research Fellowship (JRF) And Research Associateship (RA) For Foreign Nationals (`central` / `Central`)
- `s25-iepg` — National Livestock Mission: Genetic Improvement of Pig Breeds - Import of Exotic Pig Germplasm (`central` / `Central`)
- `s25-sisfs-fi` — Startup India Seed Fund Scheme- For Incubators (`central` / `Central`)
- `s25-pm-kisan` — Pradhan Mantri Kisan Samman Nidhi (PM-KISAN) (`central` / `Central`)
- `s25-cnspnaw` — Nari Shakti Puraskar - National Award for Women (`central` / `Central`)
- `s25-sgngs` — Sanjay Gandhi Niradhar Grant Scheme (`state` / `Maharashtra`)
- `s25-hr-hrr` — High Risk - High Reward Research (`central` / `Central`)
- `s25-otsdfpc` — Central Assistance For One Time Settlement Of Displaced Families From PoK And Chhamb Under Prime Minister's Development Package (`central` / `Central`)
- `s25-wise-pdf` — WISE Post-Doctoral Fellowship (`central` / `Central`)
- `s25-affdf-serious-disease-treatment` — AFFDF-Financial Assistance For Treatment Of Serious Diseases To Non Pensioner Ex-Servicemen (All Ranks)/Widows (`central` / `Central`)
- `s25-gsgos` — Group Supply Of Goats And Sheep (`state` / `Maharashtra`)
- `s25-kpdgbcpd` — Karmaveer Padmashri Dadasaheb Gaikwad Birth Centenary And Prize Distribution (`state` / `Maharashtra`)
- `s25-lbssk-suy` — Loan Based Schemes For Safai Karamchari - Swachhta Udyami Yojana – Swachhta Se Sampannta Ki Aur (`central` / `Central`)
