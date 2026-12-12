-- Experiment 2: Data Warehouse Implementation
-- Retail Sales Data Warehouse
-- Database: SQLite
-- Schema: Star Schema

PRAGMA foreign_keys = ON;

-- Remove existing tables in dependency order

DROP TABLE IF EXISTS fact_sales;
DROP TABLE IF EXISTS dim_date;
DROP TABLE IF EXISTS dim_product;
DROP TABLE IF EXISTS dim_customer;
DROP TABLE IF EXISTS dim_location;

-- Date Dimension

CREATE TABLE dim_date (
    date_id INTEGER PRIMARY KEY,
    full_date TEXT NOT NULL UNIQUE,
    day INTEGER NOT NULL CHECK (day BETWEEN 1 AND 31),
    month INTEGER NOT NULL CHECK (month BETWEEN 1 AND 12),
    quarter INTEGER NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    year INTEGER NOT NULL
);

-- Product Dimension

CREATE TABLE dim_product (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL
);

-- Customer Dimension

CREATE TABLE dim_customer (
    customer_id INTEGER PRIMARY KEY,
    customer_name TEXT NOT NULL,
    segment TEXT NOT NULL,
    UNIQUE (customer_name, segment)
);

-- Location Dimension

CREATE TABLE dim_location (
    location_id INTEGER PRIMARY KEY,
    city TEXT NOT NULL,
    state TEXT NOT NULL,
    country TEXT NOT NULL,
    UNIQUE (city, state, country)
);

-- Sales Fact Table

CREATE TABLE fact_sales (
    sale_id INTEGER PRIMARY KEY,
    date_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    customer_id INTEGER NOT NULL,
    location_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price INTEGER NOT NULL CHECK (unit_price >= 0),
    sales_amount INTEGER NOT NULL,

    CHECK (sales_amount = quantity * unit_price),

    FOREIGN KEY (date_id)
        REFERENCES dim_date(date_id),

    FOREIGN KEY (product_id)
        REFERENCES dim_product(product_id),

    FOREIGN KEY (customer_id)
        REFERENCES dim_customer(customer_id),

    FOREIGN KEY (location_id)
        REFERENCES dim_location(location_id)
);

-- Indexes for analytical joins

CREATE INDEX idx_sales_date
ON fact_sales(date_id);

CREATE INDEX idx_sales_product
ON fact_sales(product_id);

CREATE INDEX idx_sales_customer
ON fact_sales(customer_id);

CREATE INDEX idx_sales_location
ON fact_sales(location_id);

-- Analytical View

CREATE VIEW IF NOT EXISTS sales_analysis AS
SELECT
    f.sale_id,
    d.full_date,
    d.day,
    d.month,
    d.quarter,
    d.year,
    p.product_name,
    p.category,
    c.customer_name,
    c.segment,
    l.city,
    l.state,
    l.country,
    f.quantity,
    f.unit_price,
    f.sales_amount
FROM fact_sales AS f
JOIN dim_date AS d
    ON f.date_id = d.date_id
JOIN dim_product AS p
    ON f.product_id = p.product_id
JOIN dim_customer AS c
    ON f.customer_id = c.customer_id
JOIN dim_location AS l
    ON f.location_id = l.location_id;
