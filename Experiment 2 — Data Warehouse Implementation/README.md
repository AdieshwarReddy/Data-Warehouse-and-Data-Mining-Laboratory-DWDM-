# Experiment 2: Data Warehouse Implementation

## Aim

To design and implement a data warehouse
using a star schema and perform analytical
operations using SQL and Python.

## Objectives

- Understand data warehouse architecture.
- Understand OLTP and OLAP systems.
- Implement a star schema.
- Create fact and dimension tables.
- Implement the ETL process.
- Perform multidimensional data analysis.
- Implement roll-up and drill-down.
- Implement slice and dice operations.
- Demonstrate pivot operations.
- Generate analytical reports.

## Software Requirements

- Python 3.x
- SQLite
- SQL
- Pandas
- Matplotlib
- Seaborn
- Visual Studio Code

## Theory

A data warehouse is a centralized repository
of integrated data collected from different
sources for analytical processing and
decision-making.

Unlike operational databases, data warehouses
are designed primarily for reporting,
historical analysis and business intelligence.

## Characteristics of a Data Warehouse

### 1. Subject-Oriented

Data is organized around major business
subjects such as sales, customers, products
and finance.

### 2. Integrated

Data collected from multiple sources is
combined into a consistent representation.

### 3. Time-Variant

Historical information is maintained
to support analysis over time.

### 4. Non-Volatile

Warehouse data is generally stable and
primarily accessed for analytical purposes,
although controlled loading and corrections
may occur.

## Data Warehouse Architecture

    Operational Data Sources
              |
              v
        Data Extraction
              |
              v
         Staging Area
              |
              v
       Data Transformation
              |
              v
         Data Loading
              |
              v
        Data Warehouse
              |
              v
         OLAP Analysis
              |
              v
    Reports and Business Intelligence

## ETL Process

ETL stands for Extract, Transform and Load.

### Extract

Collect data from source systems such as:

- CSV files
- Operational databases
- APIs
- Excel spreadsheets
- Enterprise applications

### Transform

Convert source data into a consistent
warehouse-compatible format.

Transformation operations include:

- Removing duplicates
- Handling missing values
- Correcting data formats
- Standardizing categories
- Validating records
- Calculating derived measures

### Load

Insert transformed records into the
warehouse fact and dimension tables.

Dimension tables are generally loaded
before dependent fact tables.

## OLTP vs OLAP

| Feature | OLTP | OLAP |
|---------|------|------|
| Full form | Online Transaction Processing | Online Analytical Processing |
| Purpose | Daily transactions | Data analysis |
| Operations | Insert, update, delete | Complex analytical queries |
| Data | Current operational data | Historical and integrated data |
| Users | Operational employees | Analysts and managers |
| Schema | Often normalized | Often dimensional |
| Queries | Short and frequent | Complex aggregations |
| Example | Billing system | Sales analysis |

## Data Warehouse Schemas

### Star Schema

A star schema contains a central fact
table connected directly to dimension tables.

Advantages:

- Simple structure
- Easy analytical queries
- Fewer joins than highly normalized schemas
- Suitable for business intelligence

### Snowflake Schema

A snowflake schema further normalizes
dimension tables into related tables.

Advantages:

- Reduced dimension redundancy
- Improved structural consistency

Limitations:

- Additional joins
- Increased query complexity

### Fact Constellation Schema

A schema containing multiple fact tables
that share one or more dimension tables.

It is also called a galaxy schema.

## Fact Table

A fact table stores measurable business
events and references to dimension tables.

Examples of measures:

- Sales quantity
- Unit price
- Sales revenue
- Discount
- Profit

## Dimension Table

A dimension table contains descriptive
attributes that provide context for facts.

Examples:

- Product
- Customer
- Location
- Date

## Warehouse Grain

The grain defines what one fact table
record represents.

In this experiment, one fact record
represents one retail sales transaction
line for a product, customer, location
and date.

Defining the grain prevents mixing
incompatible levels of detail.

## Retail Sales Warehouse

The following tables are implemented:

1. dim_date
2. dim_product
3. dim_customer
4. dim_location
5. fact_sales

## Star Schema Structure

                  dim_date
                     |
                     |
    dim_product -- fact_sales -- dim_customer
                     |
                     |
                dim_location

## Dimension Tables

### Date Dimension

| Column | Description |
|--------|-------------|
| date_id | Primary key |
| full_date | Transaction date |
| day | Day of month |
| month | Month number |
| quarter | Quarter number |
| year | Calendar year |

### Product Dimension

| Column | Description |
|--------|-------------|
| product_id | Primary key |
| product_name | Product name |
| category | Product category |

### Customer Dimension

| Column | Description |
|--------|-------------|
| customer_id | Primary key |
| customer_name | Customer name |
| segment | Customer segment |

### Location Dimension

| Column | Description |
|--------|-------------|
| location_id | Primary key |
| city | City name |
| state | State name |
| country | Country name |

## Fact Sales Table

| Column | Description |
|--------|-------------|
| sale_id | Primary key |
| date_id | Foreign key |
| product_id | Foreign key |
| customer_id | Foreign key |
| location_id | Foreign key |
| quantity | Units sold |
| unit_price | Price per unit |
| sales_amount | Total transaction amount |

Sales amount is calculated as:

    Sales Amount = Quantity * Unit Price

## Primary Key

A primary key uniquely identifies
each record in a table.

## Foreign Key

A foreign key references a key in
another table and helps maintain
referential integrity.

## Surrogate Key

An artificial identifier used to
identify a dimension record independently
of its original business attributes.

## OLAP Operations

OLAP stands for Online Analytical Processing.

It enables users to analyze data across
multiple dimensions.

### 1. Roll-Up

Aggregates detailed data into a higher
level of a hierarchy.

Example:

    Monthly Sales -> Quarterly Sales
                  -> Yearly Sales

### 2. Drill-Down

Moves from summarized data to a more
detailed level.

Example:

    Yearly Sales -> Quarterly Sales
                 -> Monthly Sales

### 3. Slice

Selects a single value of one dimension.

Example:

    Sales for the year 2025

### 4. Dice

Selects a subset using conditions
across multiple dimensions.

Example:

    Electronics sales in Hyderabad
    and Bengaluru during 2025.

### 5. Pivot

Reorients the presentation of
multidimensional data.

Example:

    Rows: Product Categories
    Columns: Cities
    Values: Total Sales

## Data Cube

A data cube represents analytical
measures across multiple dimensions.

Example dimensions:

- Product
- Location
- Time

Example measure:

- Total sales revenue

## Additive Measures

Measures that can be summed across
relevant dimensions.

Example:

    Sales amount

## Semi-Additive Measures

Measures that can be summed across
some dimensions but not all dimensions.

Example:

    Account balance across customers,
    but not necessarily across time.

## Non-Additive Measures

Measures that generally cannot be
meaningfully summed.

Examples:

- Ratios
- Percentages
- Unit prices

## Algorithm

1. Start.
2. Import required libraries.
3. Connect to the SQLite database.
4. Enable foreign key enforcement.
5. Create dimension tables.
6. Create the fact table.
7. Extract source sales records.
8. Remove duplicate source records.
9. Validate source attributes.
10. Transform dates and numerical values.
11. Calculate sales amounts.
12. Load dimension records.
13. Load fact records.
14. Verify referential integrity.
15. Perform analytical SQL queries.
16. Perform roll-up operations.
17. Perform drill-down operations.
18. Perform slice operations.
19. Perform dice operations.
20. Generate a pivot table.
21. Export analytical reports.
22. Generate visualizations.
23. Close the database connection.
24. Stop.

## Pseudocode

    CREATE_WAREHOUSE():

        ConnectToDatabase()

        CreateDateDimension()

        CreateProductDimension()

        CreateCustomerDimension()

        CreateLocationDimension()

        CreateSalesFactTable()

    ETL(SourceData):

        Records = Extract(SourceData)

        Records = RemoveDuplicates(Records)

        Records = Validate(Records)

        for Record in Records:

            TransformDate(Record)

            CalculateSalesAmount(Record)

            LoadDimensions(Record)

            LoadFactRecord(Record)

    ANALYZE():

        ExecuteRollUp()

        ExecuteDrillDown()

        ExecuteSlice()

        ExecuteDice()

        GeneratePivotTable()

        ExportReports()

## Complexity Analysis

Let:

- N = Number of sales records
- G = Number of aggregation groups
- D = Number of dimension records

| Operation | Approximate Complexity |
|-----------|------------------------|
| Data extraction | O(N) |
| Record transformation | O(N) |
| Hash-based duplicate removal | O(N) expected |
| Indexed dimension lookup | O(log D) per lookup |
| Indexed ETL loading | O(N log(N + D)) approximate |
| Hash-based aggregation | O(N) expected |
| Sort-based aggregation | O(N log N) |
| Aggregation result storage | O(G) |

Actual SQL query complexity depends on
indexes, joins, query execution plans
and database implementation.

## Applications

- Retail sales analysis
- Financial reporting
- Inventory management
- Customer behavior analysis
- Business intelligence
- Revenue forecasting
- Supply chain management
- Healthcare analytics
- Banking analytics

## Advantages

- Integrates business data.
- Supports historical analysis.
- Simplifies analytical reporting.
- Enables multidimensional analysis.
- Supports strategic decision-making.

## Limitations

- Requires data integration and maintenance.
- ETL processes can become complex.
- Warehouse data may not be real-time.
- Storage requirements can increase.
- Data quality depends on source systems.

## Result

A retail sales data warehouse is
implemented using SQLite and Python.

The experiment demonstrates star schema
design, fact and dimension tables,
ETL processing and OLAP operations.

Analytical reports and visualizations
are generated for business analysis.

## References

1. Jiawei Han, Micheline Kamber and Jian Pei,
   Data Mining: Concepts and Techniques.

2. Ralph Kimball and Margy Ross,
   The Data Warehouse Toolkit.

3. SQLite Documentation:
   https://www.sqlite.org/docs.html

4. Python SQLite Documentation:
   https://docs.python.org/3/library/sqlite3.html
