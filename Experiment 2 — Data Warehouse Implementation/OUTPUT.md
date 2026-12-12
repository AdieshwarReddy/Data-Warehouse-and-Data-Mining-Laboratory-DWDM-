# Experiment 2: Data Warehouse Implementation - Output

## Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Database | SQLite |
| Programming languages | Python and SQL |
| Schema | Star Schema |
| Business domain | Retail Sales |
| Dimension tables | 4 |
| Fact tables | 1 |
| Source records | 17 |
| Valid sales records | 16 |
| Currency | INR |

## ETL Process

### Extraction

    Extracted Records: 17

### Transformation

    Duplicate Records Removed: 1

    Valid Records: 16

    Total Sales Amount: 840000

### Loading

    Records loaded successfully.

## Warehouse Table Summary

| Table | Expected Records |
|-------|------------------|
| dim_date | 16 |
| dim_product | 5 |
| dim_customer | 6 |
| dim_location | 3 |
| fact_sales | 16 |

## Star Schema

                  dim_date
                     |
    dim_product -- fact_sales -- dim_customer
                     |
                dim_location

## Sales Amount Calculation

Example:

    Product = Laptop

    Quantity = 2

    Unit Price = 50000

    Sales Amount = 2 * 50000

                 = 100000 INR

## Overall Business Summary

| Metric | Expected Value |
|--------|----------------|
| Total transactions | 16 |
| Total quantity | 59 |
| Total revenue | 840000 |
| Average transaction value | 52500 |
| Maximum transaction value | 150000 |
| Minimum transaction value | 8000 |

## OLAP Operation 1: Roll-Up

SQL Query:

    SELECT
        year,
        SUM(quantity) AS total_quantity,
        SUM(sales_amount) AS total_sales
    FROM sales_analysis
    GROUP BY year
    ORDER BY year;

Expected Output:

| Year | Quantity | Total Sales |
|------|----------|-------------|
| 2025 | 27 | 432000 |
| 2026 | 32 | 408000 |
| Total | 59 | 840000 |

## Quarterly Aggregation

| Year | Quarter | Total Sales |
|------|---------|-------------|
| 2025 | 1 | 253000 |
| 2025 | 2 | 179000 |
| 2026 | 1 | 248000 |
| 2026 | 2 | 160000 |

## OLAP Operation 2: Drill-Down

SQL Query:

    SELECT
        year,
        month,
        SUM(sales_amount) AS total_sales
    FROM sales_analysis
    GROUP BY year, month
    ORDER BY year, month;

Expected Output:

| Year | Month | Total Sales |
|------|-------|-------------|
| 2025 | 1 | 160000 |
| 2025 | 2 | 35000 |
| 2025 | 3 | 58000 |
| 2025 | 4 | 49000 |
| 2025 | 5 | 30000 |
| 2025 | 6 | 100000 |
| 2026 | 1 | 80000 |
| 2026 | 2 | 18000 |
| 2026 | 3 | 150000 |
| 2026 | 4 | 40000 |
| 2026 | 5 | 20000 |
| 2026 | 6 | 100000 |

## OLAP Operation 3: Slice

SQL Query:

    SELECT *
    FROM sales_analysis
    WHERE year = 2025;

Expected Output:

    Transactions: 10

    Total Revenue: 432000

## OLAP Operation 4: Dice

SQL Query:

    SELECT *
    FROM sales_analysis
    WHERE year = 2025
    AND category = 'Electronics'
    AND city IN ('Hyderabad', 'Bengaluru');

Expected Output:

| Product | City | Sales Amount |
|---------|------|--------------|
| Laptop | Hyderabad | 100000 |
| Phone | Bengaluru | 60000 |
| Laptop | Bengaluru | 50000 |
| Headphones | Hyderabad | 8000 |
| Phone | Hyderabad | 40000 |
| Total | | 258000 |

## OLAP Operation 5: Pivot

Expected Output:

| Category | Bengaluru | Chennai | Hyderabad | Total |
|----------|-----------|---------|-----------|-------|
| Electronics | 130000 | 200000 | 378000 | 708000 |
| Furniture | 48000 | 69000 | 15000 | 132000 |
| Total | 178000 | 269000 | 393000 | 840000 |

## Product-Wise Sales

| Product | Quantity | Revenue |
|---------|----------|---------|
| Laptop | 8 | 400000 |
| Phone | 14 | 280000 |
| Desk | 9 | 90000 |
| Chair | 14 | 42000 |
| Headphones | 14 | 28000 |
| Total | 59 | 840000 |

## Category-Wise Sales

| Category | Quantity | Revenue |
|----------|----------|---------|
| Electronics | 36 | 708000 |
| Furniture | 23 | 132000 |
| Total | 59 | 840000 |

## Location-Wise Sales

| City | State | Revenue |
|------|-------|---------|
| Hyderabad | Telangana | 393000 |
| Chennai | Tamil Nadu | 269000 |
| Bengaluru | Karnataka | 178000 |
| Total | | 840000 |

## Customer-Wise Sales

| Customer | Revenue |
|----------|---------|
| Aarav | 259000 |
| Priya | 220000 |
| Kiran | 130000 |
| Ananya | 140000 |
| Rahul | 65000 |
| Sneha | 26000 |

The generated customer_sales.csv contains
the actual revenue-sorted query results.

## Customer Segment Analysis

| Segment | Revenue |
|---------|---------|
| Retail | 425000 |
| Corporate | 415000 |
| Total | 840000 |

## Top Three Products

| Rank | Product | Revenue |
|------|---------|---------|
| 1 | Laptop | 400000 |
| 2 | Phone | 280000 |
| 3 | Desk | 90000 |

## Warehouse Verification

The program checks:

1. Fact table record count.
2. Source and warehouse revenue agreement.
3. Source and warehouse quantity agreement.
4. Analytical view record count.
5. Foreign key integrity.
6. Sales amount calculation consistency.

Expected Output:

    All 6 built-in assertions passed.

    Foreign Key Violations: 0

    Fact Records: 16

    Warehouse Revenue: 840000

## Generated Database

    retail_warehouse.db

The database contains the star schema,
indexes and analytical view.

The database is generated locally and
excluded by the repository .gitignore.

## Generated Output Files

    outputs/
    ├── source_sales.csv
    ├── transformed_sales.csv
    ├── dim_date.csv
    ├── dim_product.csv
    ├── dim_customer.csv
    ├── dim_location.csv
    ├── fact_sales.csv
    ├── warehouse_summary.csv
    ├── yearly_sales.csv
    ├── quarterly_sales.csv
    ├── monthly_sales.csv
    ├── slice_results.csv
    ├── dice_results.csv
    ├── pivot_sales.csv
    ├── product_sales.csv
    ├── category_sales.csv
    ├── location_sales.csv
    ├── customer_sales.csv
    ├── segment_sales.csv
    ├── top_products.csv
    ├── business_summary.csv
    ├── yearly_sales.png
    ├── product_sales.png
    ├── category_sales.png
    ├── location_sales.png
    ├── customer_sales.png
    ├── segment_sales.png
    ├── monthly_sales_trend.png
    └── sales_pivot_heatmap.png

## Visualizations

### Yearly Sales

![Yearly Sales](outputs/yearly_sales.png)

### Monthly Sales Trend

![Monthly Sales](outputs/monthly_sales_trend.png)

### Product-Wise Sales

![Product Sales](outputs/product_sales.png)

### Category-Wise Sales

![Category Sales](outputs/category_sales.png)

### Location-Wise Sales

![Location Sales](outputs/location_sales.png)

### Customer-Wise Sales

![Customer Sales](outputs/customer_sales.png)

### Customer Segment Sales

![Segment Sales](outputs/segment_sales.png)

### Sales Pivot Heatmap

![Pivot Heatmap](outputs/sales_pivot_heatmap.png)

The above images become available after
executing the program and uploading the
generated output files.

## Test Cases

### Test Case 1: Duplicate Source Record

Input:

    Two identical sales records.

Expected Result:

    One duplicate record removed.

### Test Case 2: Invalid Quantity

Input:

    Quantity = -2

Expected Result:

    ValueError: Quantity must be positive.

### Test Case 3: Invalid Unit Price

Input:

    Unit Price = -500

Expected Result:

    ValueError: Unit price cannot be negative.

### Test Case 4: Sales Amount Calculation

Input:

    Quantity = 3
    Unit Price = 50000

Expected Result:

    Sales Amount = 150000

### Test Case 5: Invalid Foreign Key

Input:

    Fact record referencing a nonexistent
    dimension identifier.

Expected Result:

    SQLite IntegrityError.

### Test Case 6: Roll-Up

Input:

    Group sales records by year.

Expected Result:

    Yearly sales totals.

### Test Case 7: Drill-Down

Input:

    Group sales records by year and month.

Expected Result:

    Monthly sales totals.

### Test Case 8: Slice

Input:

    Year = 2025

Expected Result:

    Only sales records from 2025.

### Test Case 9: Dice

Input:

    Year = 2025
    Category = Electronics
    Cities = Hyderabad and Bengaluru

Expected Result:

    Five matching sales records.

### Test Case 10: Pivot

Input:

    Category as rows.
    City as columns.
    Revenue as values.

Expected Result:

    Multidimensional sales summary.

## Observations

1. A star schema simplifies analytical queries.

2. Dimension tables describe business events.

3. Fact tables contain measurable events.

4. ETL converts source records into
   warehouse-compatible records.

5. Foreign keys maintain referential integrity.

6. Roll-up produces higher-level summaries.

7. Drill-down provides more detailed analysis.

8. Slice selects a single dimension value.

9. Dice filters across multiple dimensions.

10. Pivot reorganizes analytical results.

11. SQL aggregation supports business reporting.

12. Warehouse measures can be reconciled
    against transformed source data.

## Result

A retail sales data warehouse is designed
using a star schema and implemented
using Python, SQL and SQLite.

ETL processing and OLAP operations
are demonstrated using synthetic
retail sales transactions.

Analytical reports and visualizations
are generated for business intelligence.

## Verification Status

The displayed results are expected values
calculated from the supplied synthetic data.

Actual database execution, assertion
results, generated CSV files and charts
must be verified before submission.
