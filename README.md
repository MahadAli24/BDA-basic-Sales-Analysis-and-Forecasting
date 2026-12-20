# BDA Basic Sales Analysis and Forecasting

A beginner-friendly Big Data project that combines **Apache Spark, Spark MLlib, and Flask** to analyze sales data and predict sales using Linear Regression.

## Project Overview

This project performs sales data processing and machine learning using Apache Spark. It analyzes historical sales records, calculates business statistics, groups revenue by product category, identifies high-sales records, and predicts sales using a trained Linear Regression model.

A Flask application integrates Spark processing and machine learning, making the results accessible through REST API endpoints in JSON format.

## Technologies Used

- **Python** – Main programming language
- **Apache Spark (PySpark)** – Big Data processing
- **Spark SQL** – Data filtering, aggregation, and grouping
- **Spark MLlib** – Machine learning
- **Linear Regression** – Sales prediction algorithm
- **Flask** – Web application and REST APIs
- **CSV** – Dataset storage

## Project Features

### 1. Sales Data Processing Using Spark SQL

The project performs three main data-processing operations:

- **Aggregation:** Calculates total records, total revenue, average sales, highest sales, and lowest sales.
- **Grouping:** Calculates total revenue for each product category (Electronics, Clothing, and Food).
- **Filtering:** Retrieves sales records where total sales are greater than or equal to 1000.

### 2. Machine Learning Using Spark MLlib

A Linear Regression model is used to predict sales.

**Input Features:**

- Day Number
- Advertising
- Previous Day Sales

**Target Variable:**

- Total Sales

The dataset is divided chronologically into:

- 80% Training Data
- 20% Testing Data

The model learns from the training records and generates predictions for the testing records.

### 3. Model Evaluation

The model's performance is evaluated using **Root Mean Squared Error (RMSE)**.

The project also calculates individual prediction errors to compare actual sales with predicted sales.

### 4. Flask REST API Integration

Flask connects Spark SQL processing and Spark MLlib with three API endpoints.

| Endpoint     | Description                                                                             |
| ------------ | --------------------------------------------------------------------------------------- |
| `/sales`     | Returns all sales records                                                               |
| `/analytics` | Returns overall sales statistics and category-wise revenue                              |
| `/forecast`  | Returns testing predictions, actual sales, individual prediction errors, and model RMSE |

## Dataset

The project uses `sales.csv`, containing 40 sales records.

**Dataset Columns:**

| Column             | Description             |
| ------------------ | ----------------------- |
| day_number         | Sequential sales day    |
| date               | Sales date              |
| category           | Product category        |
| units_sold         | Number of units sold    |
| unit_price         | Price per unit          |
| advertising        | Advertising expenditure |
| previous_day_sales | Previous day's sales    |
| total_sales        | Actual total sales      |

## Project Structure

```text
BDA-basic-Sales-Analysis-and-Forecasting/
│
├── app.py
├── sales.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MahadAli24/BDA-basic-Sales-Analysis-and-Forecasting.git
```

### 2. Open the Project Folder

```bash
cd BDA-basic-Sales-Analysis-and-Forecasting
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

The Flask application will start locally.

## API Usage

After running the application, open the following URLs in your browser:

**Get All Sales Records**

```text
http://127.0.0.1:5000/sales
```

**Get Sales Analytics**

```text
http://127.0.0.1:5000/analytics
```

**Get Machine Learning Predictions**

```text
http://127.0.0.1:5000/forecast
```

All three endpoints return JSON responses.

## Machine Learning Workflow

1. Load historical sales data using PySpark.
2. Prepare input features using VectorAssembler.
3. Sort records chronologically.
4. Split the dataset into 80% training and 20% testing data.
5. Train a Linear Regression model using Spark MLlib.
6. Generate predictions for testing records.
7. Compare actual and predicted sales.
8. Evaluate model performance using RMSE.
9. Return the results through Flask APIs.

## Learning Objectives

This project demonstrates practical implementation of:

- Big Data processing using Apache Spark.
- Data analysis using Spark SQL.
- Machine learning using Spark MLlib.
- Regression-based sales prediction.
- Model evaluation using RMSE.
- REST API development using Flask.
- Integration of Big Data processing, machine learning, and web applications.

## Author

MahadAli24

Developed as a Big Data academic project.
