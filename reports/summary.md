# Dataset Build Summary Report

## 1. Input & Output Counts per Folder

### Scheme Sources (`rag_schemes`)

| Source Folder | Input Rows | Parsed | Dropped | Merged Out | Final Kept | Drop Reasons |
|---|---:|---:|---:|---:|---:|---|
| `indian-government-schemes-2025` | 4693 | 4689 | 4 | 466 | 4223 | missing_summary:4 |
| `MyScheme India 4670 Govt Welfare Schemes` | 4670 | 4670 | 0 | 4579 | 91 | none |
| `AarogyaMitra -Rural Healthcare & AI Knowledge Base` | 3534 | 3534 | 0 | 3532 | 2 | none |
| `indian_government_schemes_enriched` | 4702 | 4702 | 0 | 4589 | 113 | none |
| `updated_data` | 3400 | 3400 | 0 | 3293 | 107 | none |

- **Total scheme records parsed**: 20995
- **Total scheme records dropped in adapters**: 4
- **Total duplicates merged**: 16459 (plus 52 `possible_duplicate` cross-level/state pairs logged)
- **Total final unique schemes in `schemes.jsonl`**: 4536
- **Total schemes flagged `needs_review = true`**: 4536

### QA Sources (`qa_finetune` + MyScheme FAQs)

| Source Dataset | Input Pairs | Kept | Dropped | Matched Facts | Unmatched Facts | Drop Reasons |
|---|---:|---:|---:|---:|---:|---|
| `MyScheme India 4670 Govt Welfare Schemes (FAQs)` | 51435 | 43263 | 8172 | 9301 | 1950 | question_under_5_words:1093, exact_duplicate_qa:6420, answer_under_5_words:657, empty_answer:2 |
| `adaption-government-schemes-v1` | 840 | 836 | 4 | 0 | 42 | exact_duplicate_qa:4 |
| `adaption-india-govt-schemes-qa` | 72 | 72 | 0 | 3 | 3 | none |
| `indian government schemes dataset english & hindi` | 6946 | 6874 | 72 | 174 | 532 | question_under_5_words:64, answer_under_5_words:8 |

- **Total final QA pairs in `qa_pairs.jsonl`**: 51045
- **Total QA pairs dropped**: 8248
- **Total QA pairs with `source_fact_check = "unmatched"`**: 2527

### Language-Only & Excluded Sources (Phase 7 & Phase 2)

- **`AI4Bharat IndicAlign`** (`language_only`, license: `cc-by-4.0`): 47 `.parquet` files present on disk as unhydrated Git LFS pointers (0 readable rows locally). Left untouched and excluded from `schemes.jsonl` and `qa_pairs.jsonl`.
- **`marathi_news_headlines`** (`language_only`, license: `not stated`): 12,092 Marathi news headline classification rows (`train.csv`: 9,673, `valid.csv`: 2,419). Left untouched and excluded from `schemes.jsonl` and `qa_pairs.jsonl`.
- **`indian-government-schemes-data-analysis.ipynb`** (`exclude`, moved to `data/raw/_excluded/`): Jupyter analysis notebook code, not dataset records.
- **`Indian Govt Schemes Data - July 2026`** (`exclude`, duplicate of `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, 3,534 rows, license: `not stated`): Excluded (0 unique fields over AarogyaMitra).
- **`Indian Government Schemes Data - September 2026`** (`exclude`, duplicate subset of `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, 502 rows, license: `not stated`): Excluded (100% identical subset).
- **`added_schemes_csv`** (`exclude`, duplicate of `indian-government-schemes-2025`, 4,693 rows, license: `not stated`): Excluded (100% SHA-256 byte-for-byte duplicate of `indian-government-schemes-2025/Schemes.csv`).
- **`added_indian_govt_schemes_en_hi`** (`exclude`, duplicate of `indian government schemes dataset english & hindi`, 3,473 rows, license: `not stated`): Excluded (100% SHA-256 byte-for-byte duplicate).
- **`Indian Government Scheme Eligibility Dataset`** (`exclude`, 1,500 rows, license: `not stated`): Excluded (synthetic/inaccurate eligibility mappings).
- **`sakhi`** (`exclude`, 2,558 parquet rows across 4 files, license: `cc-by-4.0`): Excluded (clinical maternal-health QA benchmark, out of scope).
- **`IndianLegal-QA` & `indian-legal-documents`** (`exclude`, moved to `data/raw/_excluded/`): Legal domain out of scope.

## 2. Breakdown by Category, Level, and State

### By Category

| Category | Count |
|---|---:|
| Education | 1030 |
| Agriculture | 786 |
| Social Security | 725 |
| Employment | 461 |
| Women & Child | 455 |
| Other | 302 |
| Skill Development | 285 |
| Health | 261 |
| Finance | 119 |
| Housing | 112 |

### By Level

| Level | Count |
|---|---:|
| state | 3711 |
| central | 744 |
| null | 81 |

### By State / UT (Top 20)

| State / UT | Count |
|---|---:|
| Central / Unspecified | 825 |
| Gujarat | 547 |
| Uttarakhand | 430 |
| Madhya Pradesh | 280 |
| Goa | 257 |
| Puducherry | 213 |
| Haryana | 209 |
| Tamil Nadu | 200 |
| Rajasthan | 152 |
| Bihar | 103 |
| Chhattisgarh | 102 |
| Jharkhand | 87 |
| Odisha | 84 |
| Maharashtra | 80 |
| Kerala | 80 |
| Meghalaya | 79 |
| West Bengal | 75 |
| Dadra & Nagar Haveli and Daman & Diu | 70 |
| Assam | 69 |
| Himachal Pradesh | 67 |

## 3. Language Share

- **Schemes (`schemes.jsonl`)**: `en`: 4534 (99.96%), `other`: 2 (0.04%)
- **QA Pairs (`qa_pairs.jsonl`)**: `en`: 46831 (91.74%), `other`: 4214 (8.26%)

## 4. Licenses Found Across All Inspected Folders

| License | Folders |
|---|---|
| `cc-by-4.0` | `AI4Bharat IndicAlign`, `indian-government-schemes-2025`, `sakhi` |
| `not stated` | `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, `adaption-government-schemes-v1`, `adaption-india-govt-schemes-qa`, `added_indian_govt_schemes_en_hi`, `added_schemes_csv`, `Indian Government Scheme Eligibility Dataset`, `Indian Government Schemes Data - September 2026`, `indian government schemes dataset english & hindi`, `Indian Govt Schemes Data - July 2026`, `indian_government_schemes_enriched`, `marathi_news_headlines`, `MyScheme India 4670 Govt Welfare Schemes`, `updated_data` |

## 5. Full Decisions Log (`reports/decisions.md`)

# Pipeline Decisions Log

## Phase 0: Workspace Setup & Cleanup
1. **Project layout initialization**: The downloaded dataset folders were initially located in the workspace root (`Ai BuildFest/`). Moved all dataset folders into `data/raw/` and excluded folders into `data/raw/_excluded/` to match the required `data/raw/`, `data/parsed/`, `data/merged/`, `reports/`, `scripts/` structure.
2. **`__MACOSX` and root PDFs**: Checked workspace recursively; no `__MACOSX/` folder and no `.pdf` files were present in `data/raw/`.
3. **`IndianLegal-QA`** -> moved to `data/raw/_excluded/IndianLegal-QA`
   - **Reason**: Legal domain is out of scope for Indian government welfare schemes.
4. **`indian-legal-documents`** -> moved to `data/raw/_excluded/indian-legal-documents`
   - **Reason**: Legal domain is out of scope for Indian government welfare schemes.
5. **`indian-government-schemes-data-analysis.ipynb`** -> moved to `data/raw/_excluded/indian-government-schemes-data-analysis.ipynb`
   - **Reason**: Jupyter EDA notebook code, not raw scheme/QA dataset records.

---

## Phase 2: Dataset Classifications & Reasoning

| Folder | Content Type | `keep_for` | `duplicate_of` | Confidence | License |
|---|---|---|---|---|---|
| `indian-government-schemes-2025` | scheme facts | `rag_schemes` | - | high | `cc-by-4.0` |
| `MyScheme India 4670 Govt Welfare Schemes` | scheme facts + QA pairs | `rag_schemes` | - | high | `not stated` |
| `AarogyaMitra -Rural Healthcare & AI Knowledge Base` | scheme facts | `rag_schemes` | - | high | `not stated` |
| `Indian Govt Schemes Data - July 2026` | scheme facts | `exclude` | `AarogyaMitra -Rural Healthcare & AI Knowledge Base` | high | `not stated` |
| `Indian Government Schemes Data - September 2026` | scheme facts | `exclude` | `AarogyaMitra -Rural Healthcare & AI Knowledge Base` | high | `not stated` |
| `adaption-government-schemes-v1` | QA pairs | `qa_finetune` | - | high | `not stated` |
| `adaption-india-govt-schemes-qa` | QA pairs | `qa_finetune` | - | medium | `not stated` |
| `indian government schemes dataset english & hindi` | QA pairs | `qa_finetune` | - | high | `not stated` |
| `Indian Government Scheme Eligibility Dataset` | other (synthetic eligibility table) | `exclude` | - | high | `not stated` |
| `AI4Bharat IndicAlign` | language data (Git LFS pointers) | `language_only` | - | high | `cc-by-4.0` |
| `sakhi` | other (clinical maternal-health QA) | `exclude` | - | high | `cc-by-4.0` |
| `updated_data` | scheme facts | `rag_schemes` | - | high | `not stated` |
| `added_schemes_csv` | scheme facts (exact SHA-256 duplicate) | `exclude` | `indian-government-schemes-2025` | high | `not stated` |
| `added_indian_govt_schemes_en_hi` | QA pairs (exact SHA-256 duplicate) | `exclude` | `indian government schemes dataset english & hindi` | high | `not stated` |
| `indian_government_schemes_enriched` | scheme facts | `rag_schemes` | - | high | `not stated` |
| `marathi_news_headlines` | language data (Marathi news headlines) | `language_only` | - | high | `not stated` |

### Detailed Reasoning & Conservative Judgment Calls

1. **`indian-government-schemes-2025` (`rag_schemes`, high confidence)**
   - Contains 4,693 scheme records in `Schemes.csv` with CC-BY-4.0 license, `scraped_at` timestamps in July 2026, `official_url`, `apply_url`, and machine-parsed eligibility fields (`eligibility_age_min`, `eligibility_age_max`, `eligibility_gender`, `eligibility_caste`, `eligibility_income_max`, `eligibility_disability`, `eligibility_bpl`).
   - Although overlapping heavily with `MyScheme India 4670 Govt Welfare Schemes` (4,569 shared slugs), it includes 124 unique slugs not in MyScheme 4670 and structured eligibility attributes. Kept for `rag_schemes` and deduplicated in Phase 5.
   - **Conservative choice**: Treated literal `"null"` strings in CSV columns (e.g., 3,640 `"null"` in `eligibility_age_min`, 3,914 `"null"` in `eligibility_income_max`) as `null`, never `0` or empty string.

2. **`MyScheme India 4670 Govt Welfare Schemes` (`rag_schemes` + FAQs to `qa_finetune`, high confidence)**
   - Contains `schemes.csv` (4,670 scheme records) and `schemes_faqs.csv` (51,435 scheme FAQ QA pairs).
   - Has 101 scheme slugs absent from `indian-government-schemes-2025`, plus `exclusions`, `scheme_open_date`, `scheme_close_date`, and `references`.
   - **Judgment call**: Kept `schemes.csv` for `rag_schemes` (merged with `indian-government-schemes-2025` in Phase 5) and routed `schemes_faqs.csv` through Phase 6 QA processing (`qa_pairs.jsonl`) rather than ignoring 51,435 official FAQ pairs.

3. **`AarogyaMitra -Rural Healthcare & AI Knowledge Base` (`rag_schemes`, high confidence)**
   - Contains `structured_govt_schemes_converted.csv` (3,534 schemes). Despite its folder name, it covers all welfare sectors across India (3,534 MyScheme-derived schemes), not only healthcare. Kept for `rag_schemes` so Phase 5 preserves its 1 non-overlapping slug (`3,533/3,534` overlap with MyScheme) and merges URLs/metadata.

4. **`Indian Govt Schemes Data - July 2026` (`exclude`, duplicate of `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, high confidence)**
   - Contains `structured.csv` with the exact same 3,534 scheme slugs as `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, but is strictly less complete: 1,258 fewer non-empty field values (e.g., 3,319 vs 3,533 non-empty `benefits`, 3,189 vs 3,531 non-empty `documents`, 3,046 vs 3,534 non-empty `state`) and 0 fields populated exclusively in July 2026. Marked `duplicate_of = AarogyaMitra -Rural Healthcare & AI Knowledge Base`.

5. **`Indian Government Schemes Data - September 2026` (`exclude`, duplicate subset of `AarogyaMitra -Rural Healthcare & AI Knowledge Base`, high confidence)**
   - Contains `aarogyamitra_govt_health_related_schemes_converted.csv` (502 rows). All 502 rows are 100% identical on `slug`, `benefits`, and `source_url` to the health-related subset inside `AarogyaMitra -Rural Healthcare & AI Knowledge Base`. Marked `duplicate_of = AarogyaMitra -Rural Healthcare & AI Knowledge Base` so records are not duplicated.

6. **`adaption-government-schemes-v1` (`qa_finetune`, high confidence)**
   - Contains 840 multilingual (94.29% Indic script + English) citizen query-and-resolution pairs (`user_query`, `combined_completition`) regarding Indian government schemes. Kept strictly separate in `qa_pairs.jsonl` (Phase 6), never used as scheme facts.

7. **`adaption-india-govt-schemes-qa` (`qa_finetune`, medium confidence)**
   - Contains 72 multilingual prompt-completion pairs (`enhanced_prompt`, `enhanced_completion`) across 59 scheme names in Indic languages.
   - **Conservative choice**: Classified as `qa_finetune` (not `rag_schemes`) because the completions are LLM-generated summaries from prompts and the dataset card lists inconsistent language tags (`es`, `id`). Fact-checked against `schemes.jsonl` in Phase 6.

8. **`indian government schemes dataset english & hindi` (`qa_finetune`, high confidence)**
   - Contains 3,473 bilingual QA rows with both Hindi (`question`, `answer`) and English (`question_english`, `answer_english`) columns.
   - **Conservative choice**: Emitted both language variants into `qa_pairs.jsonl` (flagged for numeric fact-checking against `schemes.jsonl`), after observing machine-translation artifacts in `answer_english` (e.g., `"Digital India"` translated as `"blog India's initiative"`). Never copied into scheme records.

9. **`Indian Government Scheme Eligibility Dataset` (`exclude`, high confidence)**
   - Contains 1,500 tabular rows mapping `(Age, Annual_Income_INR, State, Category)` to one of 7 `Eligible_Scheme` labels.
   - **Conservative choice**: Excluded as synthetic/unreliable. Inspection found demonstrably false eligibility labels (e.g., Age 70 labeled eligible for Atal Pension Yojana, whose statutory entry age is 18–40; Age 37 with ₹986,785 income labeled eligible for National Scholarship). Including this would harm real citizens.

10. **`AI4Bharat IndicAlign` (`language_only`, high confidence)**
    - General Indic instruction/alignment & toxicity corpus (`cc-by-4.0`), unrelated to government schemes. All 47 `.parquet` files locally present are unhydrated Git LFS pointers (0 readable rows on disk). Left untouched per Phase 7 and counted in `reports/summary.md`.

11. **`sakhi` (`exclude`, high confidence)**
    - Contains maternal and reproductive clinical health QA & LLM evaluation rubrics (`cc-by-4.0`, `SimPPL/sakhi`). Out of scope for Indian government welfare schemes.

### Cross-Pipeline Conservative Choices (Phases 4–6)
12. **Scheme `status` defaults to `"unknown"` when unverified**: Only `MyScheme India 4670` provides `scheme_close_date` (50 schemes closed `< 2026-12-10`, 6 active `>= 2026-12-10`). For schemes without an explicit closing date or active-status proof, `status` is conservatively set to `"unknown"` (triggering `needs_review = true`) rather than assuming all scraped schemes remain open.
13. **Strict `https://` requirement for `official_url`**: Only valid `https://` URLs are placed in `official_url`; `http://` links or non-URL strings are retained in `source_urls` while setting `official_url = null` and flagging `needs_review = true`.
14. **No silent lakh/crore conversions or synthetic eligibility parsing**: `eligibility.max_income` is only populated when the source explicitly provides an unambiguous integer/numeric value (`indian-government-schemes-2025`'s `eligibility_income_max`), never guessed from prose.
15. **Conservative `level` and `state` mapping**: `"Pan India"` or `"Central"` in source `state` maps to `level = "central"` and `state = null`; `"State/ UT"` with a valid state/UT name maps to `level = "state"` and `state = <State Name>`; if `level = "state"` lacks a state name, both are flagged and handled conservatively (`level = null` if unclear).
16. **Target language tagging (`TARGET LANGUAGE: Marathi`)**: Records in `schemes.jsonl` and `qa_pairs.jsonl` are tagged `"en"` when Latin/English, and `"mr"` when Marathi-specific or `"other"` when Devanagari/other Indic scripts are present (note: `schemes.jsonl` has `"en"` / `"other"` per Phase 4/9 schema; `qa_pairs.jsonl` uses `"en"` / `"other"` per Phase 6 schema, with Devanagari/Indic share reported in `summary.md`).
17. **Deduplication guard on shared portal `official_url`s**: Inspection found 228 non-MyScheme `official_url` domain+paths (such as `mariyojana.gujarat.gov.in/schemeatoz.aspx`, `kms.saralharyana.nic.in/viewdoc`, and state PDF handbooks) shared across dozens of unrelated schemes in `AarogyaMitra`. Conservatively, URL-based deduplication only merges records when the URL is a scheme-specific `myscheme.gov.in/schemes/<slug>` path OR the scheme names share >= 0.5 Jaccard token overlap (and compatible `level`/`state`), preventing false collapses across distinct schemes.
18. **Added files handling (`updated_data`, `added_schemes_csv`, `added_indian_govt_schemes_en_hi`)**:
    - `added_schemes_csv/Schemes.csv` and `added_indian_govt_schemes_en_hi/indian government schemes dataset english and hindi.csv` are 100% SHA-256 byte-for-byte identical to existing files in `indian-government-schemes-2025` and `indian government schemes dataset english & hindi`, so both are excluded as exact duplicates.
    - `updated_data/updated_data.csv` (3,400 scheme rows, 78 unique slugs absent from existing sources) is included under `rag_schemes` via `scripts/adapters/updated_data.py`. Because `updated_data.csv` lacks `state` and `official_url` columns, `"State"` rows conservatively set `level = null, state = null` with `state_level_missing_state` and `missing_official_url` flagged. In Phase 5, records missing `level`/`state` are merged with richer counterparts only when both exact normalized name AND underlying slug match (`name_and_slug_missing_state_in_source`), retaining genuinely new schemes safely.
19. **Second batch of 4 added files (`indian_government_schemes.csv`, `train.csv`, `valid.csv`, `indian-government-schemes-data-analysis.ipynb`)**:
    - `indian_government_schemes.csv` (`data/raw/indian_government_schemes_enriched/`, 4,702 rows): Classified `rag_schemes` via `scripts/adapters/indian_govt_schemes_enriched.py`. Contains 20 manually verified seed schemes plus 4,682 rows derived from `indian-government-schemes-2025`. Conservatively, `min_age_inferred`, `max_age_inferred`, `income_inferred`, and `benefit_value_numeric` are ignored (`unmapped`) so inferred numbers never enter `eligibility` or silently convert units; only explicit `min_age`, `max_age`, and `max_annual_income` are mapped.
    - `train.csv` (9,673 rows) and `valid.csv` (2,419 rows) (`data/raw/marathi_news_headlines/`): Classified `language_only` (Marathi news headline classification with labels `state`, `entertainment`, `sports`, unrelated to welfare schemes). Left untouched and counted in `reports/summary.md`.
    - `indian-government-schemes-data-analysis.ipynb`: Moved to `data/raw/_excluded/` as Jupyter analysis code, not dataset records.
20. **Text normalization and filler document cleanup**:
    - Collapsed newlines (including literal `\\n` escapes) into single spaces in scalar scheme prose fields (`name`, `summary`, `benefits`, `eligibility_text`, `exclusions`) and converted straight double quotes `"` to single quotes `'` in scheme text fields so JSON outputs contain no `\n` or `\"` escape sequences.
    - Filtered generic non-actionable filler items from `documents_required` (e.g., `"Any Other Documents if required."`, `"Other supporting documents as required"`, `"Any other document as specified by the Department."`), while preserving specific conditional documents such as `"Caste Certificate (if applicable)"` and `"Disability certificate (if applicable)"`.

## 6. NEEDS YOUR REVIEW (Top 20 Priority Items)

- **[QA Unmatched Fact]** `adaptindia-12` (adaption-india-govt-schemes-qa, topic: `National Means Cum Merit Scholarship`): unmatched_fact_numbers(igse-nmms-007): 1.5 — Q: "Provide a clear and structured summary of the National Means Cum Merit Scholarship based on the following deta..."
- **[QA Unmatched Fact]** `adaptindia-37` (adaption-india-govt-schemes-qa, topic: `National Means Cum Merit Scholarship`): unmatched_fact_numbers(igse-nmms-007): 1.5 — Q: "Provide a clear and structured summary of the National Means Cum Merit Scholarship using the details below. En..."
- **[QA Unmatched Fact]** `adaptv1-137` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023, 18002677777 — Q: "हम पीएम विश्वकर्मा योजना में लोहार (Blacksmith) के रूप में रजिस्टर कइलीं, 5 दिन के बेसिक ट्रेनिंग पूरा कइलीं आ..."
- **[QA Unmatched Fact]** `adaptv1-172` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023 — Q: "నేను కమ్మరిగా ప్రధానమంత్రి విశ్వకర్మ పథకంలో నమోదు చేసుకున్నాను, 5 రోజుల ప్రాథమిక శిక్షణను పూర్తి చేసి, శిక్షణ ..."
- **[QA Unmatched Fact]** `adaptv1-198` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023, 18002677777 — Q: "हांवे पंतप्रधान विश्वकर्मा योजनेंत ल्हाराचो कामगार म्हणून नोंदणी केली, ५ दिसांचें मूळ प्रशिक्षण पुराय केलें आन..."
- **[QA Unmatched Fact]** `adaptv1-271` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023, 18002677777 — Q: "ਮੈਂ ਪੀ.ਐਮ. ਵਿਸ਼ਵਕਰਮਾ ਯੋਜਨਾ ਤਹਿਤ ਲੋਹਾਰ ਵਜੋਂ ਰਜਿਸਟਰੇਸ਼ਨ ਕਰਵਾਇਆ ਸੀ, 5 ਦਿਨਾਂ ਦੀ ਬੁਨਿਆਦੀ ਸਿਖਲਾਈ ਪੂਰੀ ਕੀਤੀ ਅਤੇ ਸਿਖਲਾ..."
- **[QA Unmatched Fact]** `adaptv1-291` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023, 18002677777 — Q: "मैंने पीएम विश्वकर्मा योजना के तहत लोहार (blacksmith) के रूप में पंजीकरण कराया है, 5 दिनों का बुनियादी प्रशिक्..."
- **[QA Unmatched Fact]** `adaptv1-3` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023, 18002677777 — Q: "நான் பிரதமர் விஸ்வகர்மா திட்டத்தின் கீழ் ஒரு கொல்லராகப் பதிவு செய்து, 5 நாள் அடிப்படைப் பயிற்சியை முடித்து, பய..."
- **[QA Unmatched Fact]** `adaptv1-305` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023, 18002677777 — Q: "ഞാൻ ഒരു കമ്മാരനായി (Blacksmith) പ്രധാനമന്ത്രി വിശ്വകർമ്മ പദ്ധതിയിൽ രജിസ്റ്റർ ചെയ്തു, 5 ദിവസത്തെ അടിസ്ഥാന പരിശീ..."
- **[QA Unmatched Fact]** `adaptv1-381` (adaption-government-schemes-v1, topic: `PM Vishwakarma Yojana`): unmatched_fact_numbers(s25-pmv): 2023, 18002677777 — Q: "हम प्रधानमंत्री विश्वकर्मा योजना अन्तर्गत लोहार (blacksmith) के रूप मे पंजीकरण करौलहुँ आ 5 दिनक प्रशिक्षण पूरा..."
- **[Scheme Review]** `ud-cmheess` — **Chief Minister Higher Education Encouragement Scholarship Scheme** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
- **[Scheme Review]** `ud-hpmsm` — **Haryana Pre Matric Scholarship For Minority** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
- **[Scheme Review]** `ud-iasri-scholarship` — **IASRI Scholarship For M.Sc And Ph.D** (`central` / `Central`): `missing_official_url, status_unknown`
- **[Scheme Review]** `ud-kpy` — **Kisan Pension Yojana** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
- **[Scheme Review]** `ud-mnsasy` — **Mukhyamantri Nirman Shramik Awas Sahayata Yojana** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
- **[Scheme Review]** `ud-osfst` — **Overseas Scholarships For Scheduled Tribes-Madhya Pradesh** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
- **[Scheme Review]** `ud-pm-kusum` — **Pradhan Mantri Kisan Urja Suraksha Evam Utthan Mahabhiyan Scheme For Farmers.** (`central` / `Central`): `missing_official_url, status_unknown`
- **[Scheme Review]** `ud-pmsfscs` — **Pre-matric Scholarship For SC Students - Uttarakhand** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
- **[Scheme Review]** `ud-pmssfm` — **Pre-Matric Scholarship Scheme For Minority-Uttarakhand** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
- **[Scheme Review]** `ud-pmssu` — **Pre-Matric Disability Scholarship - Uttarakhand** (`None` / `State unspecified`): `state_level_missing_state, missing_official_url, status_unknown`
