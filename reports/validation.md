# Dataset Validation Report

| Check | Status | Failures |
|---|---|---:|
| Required fields and types (schemes) | PASS | 0 |
| Unique scheme IDs | PASS | 0 |
| official_url is valid https URL or null | PASS | 0 |
| level == 'state' implies non-null state | PASS | 0 |
| min_age <= max_age when both exist | PASS | 0 |
| name and summary are non-empty | PASS | 0 |
| No HTML tags or 'Share on' in scheme text fields | PASS | 0 |
| No HTML tags or 'Share on' in QA text fields | PASS | 0 |
| Non-empty source_dataset and source_license | PASS | 0 |

## Key Counts

- **Total scheme records**: 4536
- **Records with `official_url = null`**: 107
- **Records with `needs_review = true`**: 4536
- **Total QA pairs**: 51045
- **QA pairs with `source_fact_check = "unmatched"`**: 2527

## Top 10 `review_reasons`

| Reason | Count |
|---|---:|
| `status_unknown` | 4536 |
| `also_seen_in` | 4313 |
| `summary_under_20_words` | 191 |
| `missing_official_url` | 107 |
| `state_level_missing_state` | 81 |
| `missing_eligibility_text` | 4 |
| `missing_benefits` | 2 |

## Records with `official_url = null`

Total: 107 records:
- `ud-afag`
- `ud-agroforestry`
- `ud-aif`
- `ud-airavata`
- `ud-aobofpk`
- `ud-aos`
- `ud-arogya-lakshmi`
- `ud-arps`
- `ud-assp`
- `ud-atwirftnbsep`
- `ud-backward-classes`
- `ud-badp`
- `ud-bsrs`
- `ud-cbssc-amy`
- `ud-chief-minister-agriculture-and-food-processing-scheme`
- `ud-cmheess`
- `ud-cmuccscs`
- `ud-dbgmig`
- `ud-dbhs-2bhks`
- `ud-dddps-assam`
- `ud-dfbs`
- `ud-dls`
- `ud-dog`
- `ud-dysrhis`
- `ud-e-m`
- `ud-easukbocwwb`
- `ud-fafpwsn`
- `ud-fanf-pwd`
- `ud-fcssos`
- `ud-ffsfm`
- `ud-gitanjali-housing`
- `ud-gks`
- `ud-grama-jyothi`
- `ud-gsfmoddw`
- `ud-gsfmssg`
- `ud-hasukbocwwb`
- `ud-hpmsm`
- `ud-iasri-scholarship`
- `ud-icar-npanf`
- `ud-icdpsva-srgu`
- `ud-icms`
- `ud-jav`
- `ud-jc`
- `ud-jpshc`
- `ud-jpsma`
- `ud-jt`
- `ud-jvk`
- `ud-jvvd`
- `ud-kgsuk`
- `ud-kpy`
- `ud-kssy`
- `ud-kuy-movcdner`
- `ud-kv`
- `ud-mbsukbocwwb`
- `ud-mcm-min`
- `ud-mkky`
- `ud-mmhby`
- `ud-mmkyu`
- `ud-mnsasy`
- `ud-mpmsy`
- `ud-mssy`
- `ud-mukuy`
- `ud-myyyt`
- `ud-nccsis`
- `ud-ngy`
- `ud-npy`
- `ud-osfst`
- `ud-pm-kusum`
- `ud-pmsfscs`
- `ud-pmssfm`
- `ud-pmsss`
- `ud-pmssu`
- `ud-postsm`
- `ud-prerana`
- `ud-presm`
- `ud-rcmrf-kp`
- `ud-rfsms`
- `ud-rgsa`
- `ud-sahayta`
- `ud-samruddhischeme`
- `ud-sasstsap`
- `ud-serb-star`
- `ud-sfgsss`
- `ud-ssds`
- `ud-subsidy-scheme-for-taxi`
- `ud-svucy`
- `ud-tgjy`
- `ud-thasp`
- `ud-thayi-bhagya`
- `ud-tksukbocwwb`
- `ud-tps-hgv`
- `ud-trsps`
- `ud-unnati`
- `ud-usttad`
- `ud-uwps`
- `ud-vbpa`
- `ud-vpseit`
- `ud-yipjk`
- `ud-ysrc`
- `ud-ysrebcn`
- ... and 7 more (see `data/merged/needs_review.jsonl`)