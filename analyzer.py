"""
Video Game Sales Analyzer
Analyzes regional and global video game sales with pandas and matplotlib.

Usage:
    python analyzer.py --input data/vgsales.csv --start-year 2000 --end-year 2015

If no input file is supplied, the program looks for data/vgsales.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "data" / "vgsales.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

REQUIRED_COLUMNS = [
    "Name", "Platform", "Year", "Genre", "Publisher",
    "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"
]
REGION_COLUMNS = {
    "North America": "NA_Sales",
    "Europe": "EU_Sales",
    "Japan": "JP_Sales",
    "Global": "Global_Sales",
}


def parse_arguments() -> argparse.Namespace:
    """Read command-line options so the input file and year range can be changed."""
    parser = argparse.ArgumentParser(
        description="Explore video game sales by genre, region, and release year."
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        help="Path to the Kaggle vgsales.csv file (default: data/vgsales.csv)."
    )
    parser.add_argument(
        "--start-year", type=int, default=2000,
        help="First release year included in the yearly trend (default: 2000)."
    )
    parser.add_argument(
        "--end-year", type=int, default=2015,
        help="Last release year included in the yearly trend (default: 2015)."
    )
    return parser.parse_args()


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load the CSV file and report a clear error if the file cannot be found or read."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Download vgsales.csv from Kaggle and place it in the project's data folder."
        )
    try:
        data = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Could not read the CSV file: {exc}") from exc
    return data


def validate_columns(data: pd.DataFrame) -> None:
    """Check that the dataset contains the columns expected by this analysis."""
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "The CSV is missing expected columns: " + ", ".join(missing) +
            ". Make sure you are using the Kaggle Video Game Sales dataset."
        )


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean data types, remove unusable rows, and standardize numeric sales values."""
    validate_columns(data)
    cleaned = data.copy()

    # Remove rows without the game name or genre because they cannot be grouped meaningfully.
    cleaned = cleaned.dropna(subset=["Name", "Genre"])

    # Convert years and sales to numeric values; invalid text becomes NaN.
    cleaned["Year"] = pd.to_numeric(cleaned["Year"], errors="coerce")
    for column in REGION_COLUMNS.values():
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    # Exclude rows without a usable release year and convert valid years to integers.
    cleaned = cleaned.dropna(subset=["Year"])
    cleaned = cleaned[(cleaned["Year"] >= 0) & (cleaned["Year"] <= 2100)]
    cleaned["Year"] = cleaned["Year"].astype(int)

    # Sales values that are missing are treated as zero for aggregation.
    for column in REGION_COLUMNS.values():
        cleaned[column] = cleaned[column].fillna(0)

    cleaned["Genre"] = cleaned["Genre"].astype(str).str.strip()
    cleaned["Platform"] = cleaned["Platform"].fillna("Unknown").astype(str)
    cleaned["Publisher"] = cleaned["Publisher"].fillna("Unknown").astype(str)
    cleaned = cleaned[cleaned["Genre"] != ""]
    return cleaned.reset_index(drop=True)


def analyze_genre_sales(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales by genre and sort genres from highest to lowest global sales."""
    columns = list(REGION_COLUMNS.values())
    genre_sales = data.groupby("Genre")[columns].sum()
    return genre_sales.sort_values("Global_Sales", ascending=False)


def print_genre_analysis(genre_sales: pd.DataFrame) -> None:
    """Print the genre sales table and identify the leading genre in each region."""
    print("\nQUESTION 1")
    print("Which genres have the highest total sales, and does the leader vary by region?")
    print("\nTotal sales by genre (millions of units):")
    print(genre_sales.round(2).to_string())

    print("\nLeading genre by region:")
    for region, column in REGION_COLUMNS.items():
        leader = genre_sales[column].idxmax()
        total = genre_sales.loc[leader, column]
        print(f"  {region}: {leader} ({total:,.2f} million)")


def analyze_yearly_trends(
    data: pd.DataFrame, start_year: int, end_year: int
) -> pd.DataFrame:
    """Filter to the requested years and calculate releases and average global sales."""
    if start_year > end_year:
        raise ValueError("The start year must be less than or equal to the end year.")

    period = data[(data["Year"] >= start_year) & (data["Year"] <= end_year)].copy()
    yearly = period.groupby("Year").agg(
        Games_Released=("Name", "count"),
        Average_Global_Sales=("Global_Sales", "mean"),
        Total_Global_Sales=("Global_Sales", "sum"),
    )

    # Reindex to include years with no listed games, making gaps visible in the table and chart.
    all_years = pd.Index(range(start_year, end_year + 1), name="Year")
    yearly = yearly.reindex(all_years, fill_value=0)
    return yearly


def print_yearly_analysis(yearly: pd.DataFrame, start_year: int, end_year: int) -> None:
    """Print yearly counts and averages and summarize the highest-release year."""
    print("\nQUESTION 2")
    print(
        f"How did the number of games released and average global sales per game "
        f"change from {start_year} to {end_year}?"
    )
    print("\nYearly results:")
    print(yearly.round(3).to_string())

    if yearly["Games_Released"].max() > 0:
        busiest_year = int(yearly["Games_Released"].idxmax())
        busiest_count = int(yearly.loc[busiest_year, "Games_Released"])
        average = yearly.loc[busiest_year, "Average_Global_Sales"]
        print(
            f"\nThe most games in this period were released in {busiest_year}: "
            f"{busiest_count} games. Their average global sales were "
            f"{average:.3f} million per game."
        )
    else:
        print("\nNo games were found in the selected year range.")


def save_genre_chart(genre_sales: pd.DataFrame, output_dir: Path) -> Path:
    """Create and save a bar chart comparing total global sales across genres."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_path = output_dir / "global_sales_by_genre.png"

    plot_data = genre_sales["Global_Sales"].sort_values(ascending=True)
    plt.figure(figsize=(10, 6))
    plot_data.plot(kind="barh")
    plt.title("Total Global Video Game Sales by Genre")
    plt.xlabel("Global sales (millions of units)")
    plt.ylabel("Genre")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=160)
    plt.close()
    return chart_path


def save_yearly_chart(yearly: pd.DataFrame, output_dir: Path) -> Path:
    """Create and save a line chart showing how many games were released each year."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_path = output_dir / "games_released_per_year.png"

    plt.figure(figsize=(10, 6))
    plt.plot(
        yearly.index, yearly["Games_Released"],
        marker="o", linewidth=2
    )
    plt.title("Video Games Released per Year")
    plt.xlabel("Release year")
    plt.ylabel("Number of games")
    plt.xticks(yearly.index, rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=160)
    plt.close()
    return chart_path


def save_results(genre_sales: pd.DataFrame, yearly: pd.DataFrame, output_dir: Path) -> None:
    """Export the analysis tables as CSV files for review or use in a report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    genre_sales.to_csv(output_dir / "genre_sales_summary.csv")
    yearly.to_csv(output_dir / "yearly_trends.csv")


def main() -> int:
    """Run the complete workflow: load, clean, analyze, print, chart, and export."""
    args = parse_arguments()
    try:
        raw_data = load_data(args.input)
        print(f"Loaded {len(raw_data):,} rows from {args.input}")
        data = clean_data(raw_data)
        print(f"Rows after cleaning: {len(data):,}")
        print(f"Years available: {data['Year'].min()}–{data['Year'].max()}")

        genre_sales = analyze_genre_sales(data)
        print_genre_analysis(genre_sales)

        yearly = analyze_yearly_trends(data, args.start_year, args.end_year)
        print_yearly_analysis(yearly, args.start_year, args.end_year)

        genre_chart = save_genre_chart(genre_sales, OUTPUT_DIR)
        yearly_chart = save_yearly_chart(yearly, OUTPUT_DIR)
        save_results(genre_sales, yearly, OUTPUT_DIR)

        print("\nOUTPUT FILES")
        print(f"  Genre chart: {genre_chart}")
        print(f"  Yearly chart: {yearly_chart}")
        print(f"  Tables: {OUTPUT_DIR / 'genre_sales_summary.csv'}")
        print(f"          {OUTPUT_DIR / 'yearly_trends.csv'}")
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
