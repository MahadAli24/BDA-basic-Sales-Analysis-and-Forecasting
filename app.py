
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# Import libraries
from flask import Flask, jsonify
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


# Step 1: Create Flask application
app = Flask(__name__)


# Step 2: Start Spark
spark = SparkSession.builder \
    .appName("SalesAnalysis") \
    .master("local[*]") \
    .getOrCreate()


# Step 3: Load sales dataset
df = spark.read.csv(
    "sales.csv",
    header=True,
    inferSchema=True
)

df.show()


# Step 4: Create SQL table
df.createOrReplaceTempView("sales")


# Step 5: Calculate sales analytics
analytics = spark.sql("""
    SELECT
        COUNT(*) AS total_records,
        SUM(total_sales) AS total_revenue,
        AVG(total_sales) AS average_sales,
        MAX(total_sales) AS highest_sales,
        MIN(total_sales) AS lowest_sales
    FROM sales
""")

stats = analytics.first().asDict()
analytics.show()


# Step 6: Group sales by category
category_sales = spark.sql("""
    SELECT
        category,
        SUM(total_sales) AS total_revenue
    FROM sales
    GROUP BY category
""")

category_sales.show()


# Step 7: Filter high sales records
high_sales = spark.sql("""
    SELECT *
    FROM sales
    WHERE total_sales >= 1000
""")

high_sales.show()


# Step 8: Prepare machine learning data
assembler = VectorAssembler(
    inputCols=[
        "day_number",
        "advertising",
        "previous_day_sales"
    ],
    outputCol="features"
)

data = assembler.transform(df)

training_data = data.select(
    "day_number",
    "features",
    "total_sales"
)


# Step 9: Split data chronologically (80-20)

# Sort records by day
training_data = training_data.orderBy("day_number")

# Count total records
total_records = training_data.count()

# Calculate 80% of records
split_point = int(total_records * 0.8)

# First 80% for training
train = training_data.limit(split_point)

# Remaining 20% for testing
test = training_data.subtract(train)


print("Total records:", total_records)
print("Training records:", train.count())
print("Testing records:", test.count())


# Create Linear Regression model
algorithm = LinearRegression(
    featuresCol="features",
    labelCol="total_sales"
)


# Train model using training data
model = algorithm.fit(train)

print("Sales Prediction Model Trained Successfully!")


# Step 10: Test the model using testing data

predictions = model.transform(test)

print("Model Testing Results:")

predictions.select(
    "day_number",
    "total_sales",
    "prediction"
).orderBy("day_number").show()


# Calculate model error
evaluator = RegressionEvaluator(
    labelCol="total_sales",
    predictionCol="prediction",
    metricName="rmse"
)

error = evaluator.evaluate(predictions)

print("Model RMSE:", round(error, 2))


# ==================================
# API 1: Show All Sales
# ==================================

@app.route("/sales", methods=["GET"])
def sales():

    all_sales = df.collect()

    result = []

    for sale in all_sales:
        result.append(sale.asDict())

    return jsonify(result)


# ==================================
# API 2: Show Sales Analytics
# ==================================

@app.route("/analytics", methods=["GET"])
def analytics():

    categories = category_sales.collect()

    category_result = []

    for row in categories:
        category_result.append(row.asDict())

    return jsonify({
        "total_records": int(stats["total_records"]),
        "total_revenue": float(stats["total_revenue"]),
        "average_sales": round(float(stats["average_sales"]), 2),
        "highest_sales": float(stats["highest_sales"]),
        "lowest_sales": float(stats["lowest_sales"]),
        "category_sales": category_result
    })


# ==================================
# API 3: Show Model Testing Results
# ==================================


@app.route("/forecast", methods=["GET"])
def forecast():

    test_predictions = model.transform(test)

    testing_results = []

    for row in test_predictions.orderBy("day_number").collect():

        actual = float(row["total_sales"])
        predicted = float(row["prediction"])

        difference = abs(actual - predicted)

        error_percentage = (difference / actual) * 100

        testing_results.append({
            "day": int(row["day_number"]),
            "actual_sales": actual,
            "predicted_sales": round(predicted, 2),
            "difference": round(difference, 2),
            "error_percentage": round(error_percentage, 2)
        })

    return jsonify({
        "training_records": train.count(),
        "testing_records": test.count(),
        "testing_predictions": testing_results,
        "model_rmse": round(float(error), 2)
    })


# Step 11: Run Flask application
if __name__ == "__main__":

    app.run(debug=True, use_reloader=False)
