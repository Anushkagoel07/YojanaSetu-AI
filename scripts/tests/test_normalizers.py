"""Unit tests for list normalizer, date normalizer, dedupe key, and cleaning helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from adapters import indian_govt_schemes_enriched, updated_data
from utils import (
    dedupe_key,
    dedupe_name_part,
    is_valid_https_url,
    normalize_date,
    normalize_list,
    strip_html_and_noise,
    url_match_key,
)


class TestListNormalizer(unittest.TestCase):
    def test_splits_newlines_semicolons_bullets(self) -> None:
        raw = "• Aadhaar Card; PAN Card\n1. Income Certificate\n- Bank Passbook\n\n"
        self.assertEqual(
            normalize_list(raw),
            ["Aadhaar Card", "PAN Card", "Income Certificate", "Bank Passbook"],
        )

    def test_strips_html_and_deduplicates(self) -> None:
        raw = "<ul><li>Ration Card</li><li>Ration Card</li><li><br>Domicile</li></ul>"
        self.assertEqual(normalize_list(raw), ["Ration Card", "Domicile"])

    def test_placeholders_return_empty(self) -> None:
        self.assertEqual(normalize_list("null"), [])
        self.assertEqual(normalize_list("<br>"), [])
        self.assertEqual(normalize_list(None), [])

    def test_drops_filler_documents_keeps_real_conditional_docs(self) -> None:
        raw = "Aadhaar Card\nAny Other Documents if required.\nAny other document as specified by the Department.\nCaste Certificate (if applicable)"
        self.assertEqual(
            normalize_list(raw, drop_filler_docs=True),
            ["Aadhaar Card", "Caste Certificate (if applicable)"],
        )


class TestDateNormalizer(unittest.TestCase):
    def test_iso_and_timestamp(self) -> None:
        self.assertEqual(normalize_date("2026-07-05 10:07:38.558+00"), ("2026-07-05", None))
        self.assertEqual(normalize_date("2027-03-31"), ("2027-03-31", None))

    def test_unambiguous_slash_and_text_dates(self) -> None:
        self.assertEqual(normalize_date("25/12/2025"), ("2025-12-25", None))
        self.assertEqual(normalize_date("15 August 2024"), ("2024-08-15", None))
        self.assertEqual(normalize_date("July 5, 2026"), ("2026-07-05", None))

    def test_ambiguous_date_flagged(self) -> None:
        date_val, reason = normalize_date("04/07/2025")
        self.assertIsNone(date_val)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("ambiguous_date:"))

    def test_empty_date_returns_none_no_reason(self) -> None:
        self.assertEqual(normalize_date(""), (None, None))
        self.assertEqual(normalize_date("null"), (None, None))


class TestDedupeKey(unittest.TestCase):
    def test_removes_yojana_scheme_pradhan_mantri(self) -> None:
        self.assertEqual(dedupe_name_part("Pradhan Mantri Awas Yojana!"), "awas")
        self.assertEqual(dedupe_name_part("Awas Scheme"), "awas")

    def test_includes_level_and_state(self) -> None:
        k1 = dedupe_key("Pradhan Mantri Kisan Samman Nidhi Scheme", "central", None)
        k2 = dedupe_key("Kisan Samman Nidhi Yojana", "central", None)
        k3 = dedupe_key("Kisan Samman Nidhi Yojana", "state", "Gujarat")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)


class TestCleaningAndUrls(unittest.TestCase):
    def test_strip_html_and_share_on(self) -> None:
        raw = '<p>Eligible "farmers" get <b>Rs 6000</b>.</p>\\nShare on Facebook Share on Twitter'
        self.assertEqual(
            strip_html_and_noise(raw, preserve_newlines=False),
            "Eligible 'farmers' get Rs 6000 .",
        )

    def test_https_validation_and_url_key(self) -> None:
        self.assertTrue(is_valid_https_url("https://www.myscheme.gov.in/schemes/pmkisan"))
        self.assertFalse(is_valid_https_url("http://example.gov.in/scheme"))
        self.assertEqual(
            url_match_key("https://www.myscheme.gov.in/schemes/pmkisan/"),
            "myscheme.gov.in/schemes/pmkisan",
        )


class TestUpdatedDataAdapter(unittest.TestCase):
    def test_state_row_without_state_sets_level_null_and_flags(self) -> None:
        rec, err = updated_data.to_scheme({
            "scheme_name": "Arogya Lakshmi",
            "slug": "arogya-lakshmi",
            "details": "Telangana government provides one nutritious meal every day to pregnant and lactating women.",
            "benefits": "Nutritious meal daily",
            "eligibility": "Pregnant and lactating women",
            "application": "Visit Anganwadi center",
            "documents": "Aadhaar Card",
            "level": "State",
            "schemeCategory": "Women and Child",
            "": "",
            "tags": "",
        })
        self.assertIsNone(err)
        assert rec is not None
        self.assertIsNone(rec["level"])
        self.assertIsNone(rec["state"])
        self.assertIn("state_level_missing_state", rec["review_reasons"])
        self.assertIn("missing_official_url", rec["review_reasons"])


class TestEnrichedAdapter(unittest.TestCase):
    def test_ignores_inferred_eligibility_numbers(self) -> None:
        rec, err = indian_govt_schemes_enriched.to_scheme({
            "scheme_id": "test-seed-01",
            "scheme_name": "Test Farmer Support Scheme",
            "scheme_category_clean": "agriculture",
            "min_age": "18",
            "max_age": "",
            "max_annual_income": "",
            "min_age_inferred": "21",
            "max_age_inferred": "65",
            "income_inferred": "250000",
            "allowed_occupations": "farmer",
            "allowed_social_categories": "sc;st",
            "required_disability_status": "",
            "state_restricted_to_normalized": "All India",
            "gender_restricted_to": "any",
            "is_national_scheme": "True",
            "eligibility_text_clean": "Landholding farmers across India are eligible.",
            "benefit_summary": "Direct income support of Rs 6,000 per year for small and marginal landholding farmers.",
            "benefit_value_estimate": "₹6,000/year",
            "required_documents": "aadhaar;ration_card",
            "application_url": "https://example.gov.in/apply",
            "official_source_url": "https://example.gov.in/scheme",
            "last_verified_date": "2026-07-10",
        })
        self.assertIsNone(err)
        assert rec is not None
        self.assertEqual(rec["eligibility"]["min_age"], 18)
        self.assertIsNone(rec["eligibility"]["max_age"])
        self.assertIsNone(rec["eligibility"]["max_income"])
        self.assertEqual(rec["eligibility"]["social_category"], ["SC", "ST"])
        self.assertEqual(rec["eligibility"]["gender"], "all")


if __name__ == "__main__":
    unittest.main()
