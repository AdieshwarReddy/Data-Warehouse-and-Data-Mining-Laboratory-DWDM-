"""
Experiment 2: Data Warehouse Implementation

Features:
- SQLite data warehouse
- Star schema
- Fact and dimension tables
- ETL process
- Roll-up and drill-down
- Slice and dice
- Pivot analysis
- Analytical SQL queries
- CSV reports and visualizations
"""

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "retail_warehouse.db"

SQL_PATH = BASE_DIR / "DataWarehouse.sql"

OUTPUT_DIR = BASE_DIR / "outputs"


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# Extract source records

def extract_data():
    heading("ETL - EXTRACTION")

    columns = [
        "sale_id",
        "date",
        "product",
        "category",
        "customer",
        "segment",
        "city",
        "state",
        "country",
        "quantity",
        "unit_price"
    ]

    records = [
        (
            1, "2025-01-10", "Laptop",
            "Electronics", "Aarav", "Retail",
            "Hyderabad", "Telangana", "India",
            2, 50000
        ),
        (
            2, "2025-01-15", "Phone",
            "Electronics", "Ananya", "Retail",
            "Bengaluru", "Karnataka", "India",
            3, 20000
        ),
        (
            3, "2025-02-05", "Chair",
            "Furniture", "Rahul", "Corporate",
            "Hyderabad", "Telangana", "India",
            5, 3000
        ),
        (
            4, "2025-02-18", "Desk",
            "Furniture", "Priya", "Corporate",
            "Chennai", "Tamil Nadu", "India",
            2, 10000
        ),
        (
            5, "2025-03-08", "Laptop",
            "Electronics", "Kiran", "Corporate",
            "Bengaluru", "Karnataka", "India",
            1, 50000
        ),
        (
            6, "2025-03-20", "Headphones",
            "Electronics", "Sneha", "Retail",
            "Hyderabad", "Telangana", "India",
            4, 2000
        ),
        (
            7, "2025-04-12", "Chair",
            "Furniture", "Aarav", "Retail",
            "Chennai", "Tamil Nadu", "India",
            3, 3000
        ),
        (
            8, "2025-04-25", "Phone",
            "Electronics", "Ananya", "Retail",
            "Hyderabad", "Telangana", "India",
            2, 20000
        ),
        (
            9, "2025-05-10", "Desk",
            "Furniture", "Rahul", "Corporate",
            "Bengaluru", "Karnataka", "India",
            3, 10000
        ),
        (
            10, "2025-06-15", "Laptop",
            "Electronics", "Priya", "Corporate",
            "Chennai", "Tamil Nadu", "India",
            2, 50000
        ),
        (
            11, "2026-01-10", "Phone",
            "Electronics", "Kiran", "Corporate",
            "Hyderabad", "Telangana", "India",
            4, 20000
        ),
        (
            12, "2026-02-20", "Chair",
            "Furniture", "Sneha", "Retail",
            "Bengaluru", "Karnataka", "India",
            6, 3000
        ),
        (
            13, "2026-03-15", "Laptop",
            "Electronics", "Aarav", "Retail",
            "Hyderabad", "Telangana", "India",
            3, 50000
        ),
        (
            14, "2026-04-10", "Desk",
            "Furniture", "Ananya", "Retail",
            "Chennai", "Tamil Nadu", "India",
            4, 10000
        ),
        (
            15, "2026-05-12", "Headphones",
            "Electronics", "Rahul", "Corporate",
            "Bengaluru", "Karnataka", "India",
            10, 2000
        ),
        (
            16, "2026-06-20", "Phone",
            "Electronics", "Priya", "Corporate",
            "Chennai", "Tamil Nadu", "India",
            5, 20000
        )
    ]

    # Add one exact duplicate to demonstrate ETL

    records.append(records[0])

    dataframe = pd.DataFrame(
        records,
        columns=columns
    )

    print("Extracted Records:", len(dataframe))

    dataframe.to_csv(
        OUTPUT_DIR / "source_sales.csv",
        index=False
    )

    return dataframe


# Transform source records

def transform_data(dataframe):
    heading("ETL - TRANSFORMATION")

    data = dataframe.copy()

    before = len(data)

    data = data.drop_duplicates().reset_index(
        drop=True
    )

    print(
        "Duplicate Records Removed:",
        before - len(data)
    )

    if data.isna().any().any():
        raise ValueError(
            "Source contains missing values."
        )

    if data["sale_id"].duplicated().any():
        raise ValueError(
            "Conflicting sale identifiers."
        )

    text_columns = [
        "product",
        "category",
        "customer",
        "segment",
        "city",
        "state",
        "country"
    ]

    for column in text_columns:
        data[column] = (
            data[column]
            .astype(str)
            .str.strip()
        )

        if data[column].eq("").any():
            raise ValueError(
                f"Empty values in {column}"
            )

    data["date"] = pd.to_datetime(
        data["date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    for column in [
        "sale_id",
        "quantity",
        "unit_price"
    ]:
        values = pd.to_numeric(
            data[column],
            errors="raise"
        )

        if not (values % 1 == 0).all():
            raise ValueError(
                f"{column} must contain integers."
            )

        data[column] = values.astype(int)

    if (data["quantity"] <= 0).any():
        raise ValueError(
            "Quantity must be positive."
        )

    if (data["unit_price"] < 0).any():
        raise ValueError(
            "Unit price cannot be negative."
        )

    # Validate consistent product categories

    product_categories = (
        data.groupby("product")["category"]
        .nunique()
    )

    if (product_categories > 1).any():
        raise ValueError(
            "Inconsistent product categories."
        )

    data["day"] = data["date"].dt.day

    data["month"] = data["date"].dt.month

    data["quarter"] = data["date"].dt.quarter

    data["year"] = data["date"].dt.year

    data["date_id"] = (
        data["date"]
        .dt.strftime("%Y%m%d")
        .astype(int)
    )

    data["sales_amount"] = (
        data["quantity"]
        * data["unit_price"]
    )

    data["date"] = (
        data["date"].dt.strftime("%Y-%m-%d")
    )

    print("Valid Records:", len(data))

    print(
        "Total Sales Amount:",
        data["sales_amount"].sum()
    )

    data.to_csv(
        OUTPUT_DIR / "transformed_sales.csv",
        index=False
    )

    return data


# Create warehouse schema

def create_warehouse(connection):
    heading("WAREHOUSE SCHEMA CREATION")

    if not SQL_PATH.exists():
        raise FileNotFoundError(
            f"SQL file not found: {SQL_PATH}"
        )

    schema = SQL_PATH.read_text(
        encoding="utf-8"
    )

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    connection.execute(
        "DROP VIEW IF EXISTS sales_analysis"
    )

    connection.executescript(schema)

    print("Date dimension created.")
    print("Product dimension created.")
    print("Customer dimension created.")
    print("Location dimension created.")
    print("Sales fact table created.")
    print("Analytical view created.")


# Insert or retrieve product dimension key

def get_product_id(connection, name, category):
    connection.execute(
        """
        INSERT OR IGNORE INTO dim_product
        (product_name, category)
        VALUES (?, ?)
        """,
        (name, category)
    )

    result = connection.execute(
        """
        SELECT product_id
        FROM dim_product
        WHERE product_name = ?
        """,
        (name,)
    ).fetchone()

    return result[0]


# Insert or retrieve customer dimension key

def get_customer_id(connection, name, segment):
    connection.execute(
        """
        INSERT OR IGNORE INTO dim_customer
        (customer_name, segment)
        VALUES (?, ?)
        """,
        (name, segment)
    )

    result = connection.execute(
        """
        SELECT customer_id
        FROM dim_customer
        WHERE customer_name = ?
        AND segment = ?
        """,
        (name, segment)
    ).fetchone()

    return result[0]


# Insert or retrieve location dimension key

def get_location_id(
    connection,
    city,
    state,
    country
):
    connection.execute(
        """
        INSERT OR IGNORE INTO dim_location
        (city, state, country)
        VALUES (?, ?, ?)
        """,
        (city, state, country)
    )

    result = connection.execute(
        """
        SELECT location_id
        FROM dim_location
        WHERE city = ?
        AND state = ?
        AND country = ?
        """,
        (city, state, country)
    ).fetchone()

    return result[0]


# Load transformed records

def load_data(connection, dataframe):
    heading("ETL - LOADING")

    with connection:
        for row in dataframe.itertuples(
            index=False
        ):
            connection.execute(
                """
                INSERT OR IGNORE INTO dim_date
                (
                    date_id,
                    full_date,
                    day,
                    month,
                    quarter,
                    year
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    row.date_id,
                    row.date,
                    row.day,
                    row.month,
                    row.quarter,
                    row.year
                )
            )

            product_id = get_product_id(
                connection,
                row.product,
                row.category
            )

            customer_id = get_customer_id(
                connection,
                row.customer,
                row.segment
            )

            location_id = get_location_id(
                connection,
                row.city,
                row.state,
                row.country
            )

            connection.execute(
                """
                INSERT INTO fact_sales
                (
                    sale_id,
                    date_id,
                    product_id,
                    customer_id,
                    location_id,
                    quantity,
                    unit_price,
                    sales_amount
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.sale_id,
                    row.date_id,
                    product_id,
                    customer_id,
                    location_id,
                    row.quantity,
                    row.unit_price,
                    row.sales_amount
                )
            )

    print("Records loaded successfully.")


# Execute analytical query and export result

def run_query(
    connection,
    title,
    query,
    filename,
    params=()
):
    heading(title)

    dataframe = pd.read_sql_query(
        query,
        connection,
        params=params
    )

    print(dataframe.to_string(index=False))

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

    return dataframe


# Export warehouse tables

def export_tables(connection):
    tables = [
        "dim_date",
        "dim_product",
        "dim_customer",
        "dim_location",
        "fact_sales"
    ]

    records = []

    heading("WAREHOUSE TABLE SUMMARY")

    for table in tables:
        dataframe = pd.read_sql_query(
            f"SELECT * FROM {table}",
            connection
        )

        dataframe.to_csv(
            OUTPUT_DIR / f"{table}.csv",
            index=False
        )

        records.append({
            "table": table,
            "records": len(dataframe)
        })

        print(
            f"{table}: {len(dataframe)} records"
        )

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "warehouse_summary.csv",
        index=False
    )


# OLAP Roll-Up

def roll_up(connection):
    yearly = run_query(
        connection,
        "OLAP - YEARLY ROLL-UP",
        """
        SELECT
            year,
            SUM(quantity) AS total_quantity,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY year
        ORDER BY year
        """,
        "yearly_sales.csv"
    )

    quarterly = run_query(
        connection,
        "OLAP - QUARTERLY AGGREGATION",
        """
        SELECT
            year,
            quarter,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY year, quarter
        ORDER BY year, quarter
        """,
        "quarterly_sales.csv"
    )

    return yearly, quarterly


# OLAP Drill-Down

def drill_down(connection):
    return run_query(
        connection,
        "OLAP - MONTHLY DRILL-DOWN",
        """
        SELECT
            year,
            month,
            SUM(quantity) AS total_quantity,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY year, month
        ORDER BY year, month
        """,
        "monthly_sales.csv"
    )


# OLAP Slice

def slice_operation(connection, year=2025):
    return run_query(
        connection,
        f"OLAP - SLICE FOR YEAR {year}",
        """
        SELECT
            full_date,
            product_name,
            city,
            quantity,
            sales_amount
        FROM sales_analysis
        WHERE year = ?
        ORDER BY full_date
        """,
        "slice_results.csv",
        (year,)
    )


# OLAP Dice

def dice_operation(connection):
    return run_query(
        connection,
        "OLAP - DICE OPERATION",
        """
        SELECT
            full_date,
            product_name,
            category,
            city,
            sales_amount
        FROM sales_analysis
        WHERE year = ?
        AND category = ?
        AND city IN (?, ?)
        ORDER BY full_date
        """,
        "dice_results.csv",
        (
            2025,
            "Electronics",
            "Hyderabad",
            "Bengaluru"
        )
    )


# OLAP Pivot

def pivot_operation(connection):
    heading("OLAP - PIVOT OPERATION")

    data = pd.read_sql_query(
        """
        SELECT
            category,
            city,
            sales_amount
        FROM sales_analysis
        """,
        connection
    )

    pivot = pd.pivot_table(
        data,
        index="category",
        columns="city",
        values="sales_amount",
        aggfunc="sum",
        fill_value=0,
        margins=True,
        margins_name="Total"
    )

    print(pivot)

    pivot.to_csv(
        OUTPUT_DIR / "pivot_sales.csv"
    )

    return pivot


# Product-wise sales analysis

def product_analysis(connection):
    return run_query(
        connection,
        "PRODUCT-WISE SALES",
        """
        SELECT
            product_name,
            category,
            SUM(quantity) AS total_quantity,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY product_name, category
        ORDER BY total_sales DESC
        """,
        "product_sales.csv"
    )


# Category-wise sales analysis

def category_analysis(connection):
    return run_query(
        connection,
        "CATEGORY-WISE SALES",
        """
        SELECT
            category,
            SUM(quantity) AS total_quantity,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY category
        ORDER BY total_sales DESC
        """,
        "category_sales.csv"
    )


# Location-wise sales analysis

def location_analysis(connection):
    return run_query(
        connection,
        "LOCATION-WISE SALES",
        """
        SELECT
            city,
            state,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY city, state
        ORDER BY total_sales DESC
        """,
        "location_sales.csv"
    )


# Customer-wise sales analysis

def customer_analysis(connection):
    return run_query(
        connection,
        "CUSTOMER-WISE SALES",
        """
        SELECT
            customer_name,
            segment,
            COUNT(*) AS transactions,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY customer_name, segment
        ORDER BY total_sales DESC
        """,
        "customer_sales.csv"
    )


# Customer segment analysis

def segment_analysis(connection):
    return run_query(
        connection,
        "CUSTOMER SEGMENT ANALYSIS",
        """
        SELECT
            segment,
            COUNT(*) AS transactions,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY segment
        ORDER BY total_sales DESC
        """,
        "segment_sales.csv"
    )


# Top-selling products

def top_products(connection):
    return run_query(
        connection,
        "TOP THREE PRODUCTS BY REVENUE",
        """
        SELECT
            product_name,
            SUM(sales_amount) AS total_sales
        FROM sales_analysis
        GROUP BY product_name
        ORDER BY total_sales DESC
        LIMIT 3
        """,
        "top_products.csv"
    )


# Overall business summary

def business_summary(connection):
    return run_query(
        connection,
        "OVERALL BUSINESS SUMMARY",
        """
        SELECT
            COUNT(*) AS total_transactions,
            SUM(quantity) AS total_quantity,
            SUM(sales_amount) AS total_revenue,
            ROUND(AVG(sales_amount), 2)
                AS average_transaction_value,
            MAX(sales_amount)
                AS maximum_transaction_value,
            MIN(sales_amount)
                AS minimum_transaction_value
        FROM fact_sales
        """,
        "business_summary.csv"
    )


# Generate bar chart

def save_bar_chart(
    dataframe,
    x_column,
    y_column,
    title,
    filename
):
    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        dataframe[x_column].astype(str),
        dataframe[y_column]
    )

    plt.title(title)
    plt.ylabel("Sales Revenue (INR)")
    plt.xticks(rotation=20)

    for bar, value in zip(
        bars,
        dataframe[y_column]
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.margins(y=0.15)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=200
    )

    plt.close()


# Monthly sales visualization

def plot_monthly_sales(dataframe):
    data = dataframe.copy()

    data["period"] = pd.to_datetime(
        data[["year", "month"]].assign(day=1)
    )

    # Include months without recorded sales

    data = data.set_index("period")

    all_months = pd.date_range(
        data.index.min(),
        data.index.max(),
        freq="MS"
    )

    sales = data["total_sales"].reindex(
        all_months,
        fill_value=0
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        sales.index,
        sales.values,
        marker="o"
    )

    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Sales Revenue (INR)")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "monthly_sales_trend.png",
        dpi=200
    )

    plt.close()


# Pivot heatmap

def plot_pivot(pivot):
    data = pivot.drop(
        index="Total",
        columns="Total"
    )

    plt.figure(figsize=(9, 5))

    sns.heatmap(
        data,
        annot=True,
        fmt=",.0f",
        cmap="Blues"
    )

    plt.title("Category and City Sales Analysis")
    plt.xlabel("City")
    plt.ylabel("Product Category")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "sales_pivot_heatmap.png",
        dpi=200
    )

    plt.close()


# Verify warehouse integrity

def verify_warehouse(connection, transformed):
    heading("WAREHOUSE VERIFICATION")

    fact_count = connection.execute(
        "SELECT COUNT(*) FROM fact_sales"
    ).fetchone()[0]

    warehouse_total = connection.execute(
        "SELECT SUM(sales_amount) FROM fact_sales"
    ).fetchone()[0]

    warehouse_quantity = connection.execute(
        "SELECT SUM(quantity) FROM fact_sales"
    ).fetchone()[0]

    view_count = connection.execute(
        "SELECT COUNT(*) FROM sales_analysis"
    ).fetchone()[0]

    foreign_key_errors = connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    invalid_amounts = connection.execute(
        """
        SELECT COUNT(*)
        FROM fact_sales
        WHERE sales_amount != quantity * unit_price
        """
    ).fetchone()[0]

    assert fact_count == len(transformed)

    assert warehouse_total == int(
        transformed["sales_amount"].sum()
    )

    assert warehouse_quantity == int(
        transformed["quantity"].sum()
    )

    assert view_count == fact_count

    assert len(foreign_key_errors) == 0

    assert invalid_amounts == 0

    print("All 6 built-in assertions passed.")

    print("Foreign Key Violations: 0")

    print("Fact Records:", fact_count)

    print("Warehouse Revenue:", warehouse_total)


# Main program

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    heading("RETAIL SALES DATA WAREHOUSE")

    source = extract_data()

    transformed = transform_data(source)

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    try:
        create_warehouse(connection)

        load_data(
            connection,
            transformed
        )

        export_tables(connection)

        verify_warehouse(
            connection,
            transformed
        )

        yearly, quarterly = roll_up(connection)

        monthly = drill_down(connection)

        slice_operation(connection)

        dice_operation(connection)

        pivot = pivot_operation(connection)

        products = product_analysis(connection)

        categories = category_analysis(connection)

        locations = location_analysis(connection)

        customers = customer_analysis(connection)

        segments = segment_analysis(connection)

        top_products(connection)

        business_summary(connection)

        save_bar_chart(
            yearly,
            "year",
            "total_sales",
            "Yearly Sales Revenue",
            "yearly_sales.png"
        )

        save_bar_chart(
            products,
            "product_name",
            "total_sales",
            "Product-wise Sales Revenue",
            "product_sales.png"
        )

        save_bar_chart(
            categories,
            "category",
            "total_sales",
            "Category-wise Sales Revenue",
            "category_sales.png"
        )

        save_bar_chart(
            locations,
            "city",
            "total_sales",
            "City-wise Sales Revenue",
            "location_sales.png"
        )

        save_bar_chart(
            customers,
            "customer_name",
            "total_sales",
            "Customer-wise Sales Revenue",
            "customer_sales.png"
        )

        save_bar_chart(
            segments,
            "segment",
            "total_sales",
            "Customer Segment Revenue",
            "segment_sales.png"
        )

        plot_monthly_sales(monthly)

        plot_pivot(pivot)

        heading("EXPERIMENT COMPLETED")

        print("Database:", DATABASE_PATH)

        print("Output Directory:", OUTPUT_DIR)

    finally:
        connection.close()


if __name__ == "__main__":
    main()
