
from datetime import date, timedelta
from reviews import load_reviews, weekly_report


def main():
    reviews = load_reviews()

    if not reviews:
        print("No reviews found. Generate the dataset first.")
        return

    dates = [date.fromisoformat(review["date"]) for review in reviews]

    first_date = min(dates)
    last_date = max(dates)

    week_start = first_date

    print("\nTIFFINROCKET WEEKLY COMPLAINT REPORT")
    print("=" * 45)

    while week_start <= last_date:
        report = weekly_report(reviews, week_start.isoformat())

        print(f"\nWeek starting: {week_start}")
        print("-" * 45)

        if not report:
            print("No negative complaints found.")
        else:
            for item in report:
                print(f"Theme: {item['theme']}")
                print(f"Complaints: {item['count']}")
                print(f"Example: {item['example']}")
                print()

        week_start += timedelta(days=7)


if __name__ == "__main__":
    main()
