
from reviews import THEMES, SENTIMENTS, classify, weekly_report


def make_review(day, theme, sentiment, text):
    return {
        "date": f"2026-10-{day:02d}",
        "theme": theme,
        "sentiment": sentiment,
        "text": text,
    }


def test_classify_blank_and_whitespace_inputs():
    results = classify(["", "   "])

    assert len(results) == 2

    for result in results:
        assert result["theme"] in THEMES
        assert result["sentiment"] in SENTIMENTS


def test_classify_returns_exact_output_keys():
    results = classify(["The food was cold"])

    assert len(results) == 1
    assert set(results[0].keys()) == {"theme", "sentiment"}


def test_weekly_report_includes_both_week_boundaries():
    reviews = [
        make_review(4, "price", "negative", "Before the week"),
        make_review(5, "late_delivery", "negative", "First day"),
        make_review(11, "late_delivery", "negative", "Last day"),
        make_review(12, "cold_food", "negative", "After the week"),
    ]

    report = weekly_report(reviews, "2026-10-05")

    assert report == [
        {
            "theme": "late_delivery",
            "count": 2,
            "example": "First day",
        }
    ]


def test_weekly_report_sorts_ties_alphabetically():
    reviews = [
        make_review(5, "price", "negative", "Price complaint"),
        make_review(5, "cold_food", "negative", "Cold food"),
        make_review(5, "late_delivery", "negative", "Late delivery"),
    ]

    report = weekly_report(reviews, "2026-10-05")

    assert [item["theme"] for item in report] == [
        "cold_food",
        "late_delivery",
        "price",
    ]


def test_weekly_report_selects_earliest_example():
    reviews = [
        make_review(7, "price", "negative", "Later review"),
        make_review(5, "price", "negative", "Earliest review"),
        make_review(5, "price", "negative", "Same date, second review"),
    ]

    report = weekly_report(reviews, "2026-10-05")

    assert report[0]["example"] == "Earliest review"


def test_weekly_report_respects_existing_labels():
    reviews = [
        make_review(
            5,
            "price",
            "negative",
            "Wonderful food and excellent service",
        )
    ]

    report = weekly_report(reviews, "2026-10-05")

    assert report == [
        {
            "theme": "price",
            "count": 1,
            "example": "Wonderful food and excellent service",
        }
    ]


def test_weekly_report_empty_input():
    assert weekly_report([], "2026-10-05") == []
