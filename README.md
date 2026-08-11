# Linear vs Polynomial Regression – Auto MPG Prediction

This project compares **Linear Regression** and **Polynomial Regression** for predicting a vehicle's **Miles Per Gallon (MPG)** based on its **engine displacement**.

The project uses the **Auto MPG dataset** from the UCI Machine Learning Repository and evaluates both models using **Mean Squared Error (MSE)** and **R² Score**.

## 📌 Project Overview

The program performs the following steps:

1. Loads the Auto MPG dataset from the UCI Machine Learning Repository.
2. Combines the feature and target data into a Pandas DataFrame.
3. Removes missing values.
4. Uses **engine displacement** as the input feature.
5. Uses **MPG** as the target variable.
6. Splits the data into training and testing sets.
7. Trains a Linear Regression model.
8. Trains a Degree-2 Polynomial Regression model.
9. Calculates MSE and R² Score for both models.
10. Visualizes the Linear Regression fit.
11. Visualizes the Polynomial Regression fit.
12. Compares the performance of the two models.

## 🚗 Dataset

The project uses the **Auto MPG dataset** from the UCI Machine Learning Repository.

The dataset contains information about automobiles and their fuel efficiency.

The dataset is loaded using:

```python id="0s2c3g"
from ucimlrepo import fetch_ucirepo

auto_mpg = fetch_ucirepo(id=9)
```

The project focuses on two variables:

| Variable       | Description                        |
| -------------- | ---------------------------------- |
| `displacement` | Engine displacement                |
| `mpg`          | Miles Per Gallon (fuel efficiency) |

### Feature

```text id="c2z5s1"
Engine Displacement
```

### Target

```text id="k7q2y8"
Miles Per Gallon (MPG)
```

## 🧹 Data Preprocessing

The feature and target data are combined into a single DataFrame:

```python id="w7h4r2"
df = pd.concat([X_data, y_data], axis=1)
```

Missing values are removed using:

```python id="f5m1p9"
df.dropna(inplace=True)
```

The required variables are then selected:

```python id="m8x3q7"
X = df[["displacement"]]
y = df["mpg"]
```

## 🔀 Train-Test Split

The dataset is divided into:

* **80% training data**
* **20% testing data**

using:

```python id="v2d8k4"
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

The `random_state=42` parameter ensures reproducibility.

## 📈 Linear Regression

Linear Regression assumes a linear relationship between engine displacement and MPG.

The model is trained using:

```python id="p6y4q1"
linear_model = LinearRegression()

linear_model.fit(
    X_train,
    y_train
)
```

The general form of the model is:

```text id="b8v3n6"
MPG = β₀ + β₁ × Displacement
```

where:

* `β₀` is the intercept
* `β₁` is the coefficient for engine displacement

The trained model is then used to make predictions on the test data.

## 📐 Polynomial Regression

Polynomial Regression is used to model a nonlinear relationship between engine displacement and MPG.

The project uses a polynomial of **degree 2**:

```python id="n9k5r3"
poly = PolynomialFeatures(
    degree=2
)
```

The original feature is transformed into polynomial features:

```text id="j1q7s5"
1
Displacement
Displacement²
```

The resulting model can be represented as:

```text id="h4t8z2"
MPG = β₀ + β₁X + β₂X²
```

This allows the model to capture curvature in the relationship between engine displacement and fuel efficiency.

The polynomial features are generated using:

```python id="r5v2m8"
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
```

A Linear Regression model is then trained on these transformed features.

## 📏 Evaluation Metrics

Both models are evaluated using **MSE** and **R² Score**.

### Mean Squared Error (MSE)

MSE measures the average squared difference between actual and predicted values.

```text id="x6f3p1"
MSE = (1/n) Σ(yᵢ - ŷᵢ)²
```

**Lower MSE indicates better performance.**

### R² Score

R² measures how well the model explains the variation in the target variable.

```text id="q8m2s4"
R² = 1 - SS_res / SS_tot
```

A higher R² score generally indicates a better fit.

Therefore:

```text id="u5c7r9"
Lower MSE → Better
Higher R² → Better
```

## 📊 Model Comparison

The program prints the performance of both models.

Example output format:

```text id="g3k8v2"
====== Linear Regression ======
MSE : X.XXX
R2 Score : X.XXX

==== Polynomial Regression ====
MSE : X.XXX
R2 Score : X.XXX
```

The exact values depend on the dataset and train-test split.

The program then compares the models automatically:

```text id="m2n7q5"
====== Model Comparison ======
Polynomial Regression gives lower MSE
Polynomial Regression gives higher R2 Score
```

The messages may differ depending on the actual results.

## 📉 Visualization

Two separate graphs are generated.

### 1. Linear Regression Plot

The first graph displays:

* Actual data points
* Linear Regression fit
* MSE
* R² Score

The x-axis represents:

```text
Engine Displacement
```

The y-axis represents:

```text
Miles Per Gallon (MPG)
```

The fitted regression line is shown in **red**.

### 2. Polynomial Regression Plot

The second graph displays:

* Actual data points
* Degree-2 Polynomial Regression curve
* MSE
* R² Score

The polynomial regression curve is shown in **green**.

The curved fit allows the model to capture nonlinear relationships that a straight regression line may not represent well.

## 🛠️ Requirements

Install the required Python libraries:

```bash id="j4k7s9"
pip install numpy pandas matplotlib scikit-learn ucimlrepo
```

### Libraries Used

| Library      | Purpose                                                                     |
| ------------ | --------------------------------------------------------------------------- |
| NumPy        | Numerical calculations and generating prediction range                      |
| Pandas       | Data manipulation                                                           |
| Matplotlib   | Data visualization                                                          |
| Scikit-learn | Regression models, train-test split, feature transformation, and evaluation |
| ucimlrepo    | Downloading the UCI Auto MPG dataset                                        |

## ▶️ How to Run

Save the Python program as:

```text id="c8v2m6"
auto_mpg_regression.py
```

Then run:

```bash id="r7k3p1"
python auto_mpg_regression.py
```

An internet connection may be required because the dataset is retrieved from the UCI repository.

## 📁 Suggested Project Structure

```text id="q4w8n2"
auto-mpg-regression/
│
├── auto_mpg_regression.py
├── README.md
└── requirements.txt
```

Example `requirements.txt`:

```text id="s6p1x9"
numpy
pandas
matplotlib
scikit-learn
ucimlrepo
```

Install all dependencies with:

```bash id="d9h3k5"
pip install -r requirements.txt
```

## 🔍 Linear vs Polynomial Regression

| Feature             | Linear Regression | Polynomial Regression |
| ------------------- | ----------------- | --------------------- |
| Relationship        | Linear            | Nonlinear             |
| Degree              | 1                 | 2                     |
| Equation            | β₀ + β₁X          | β₀ + β₁X + β₂X²       |
| Shape               | Straight line     | Curve                 |
| Complexity          | Lower             | Higher                |
| Can model curvature | ❌                 | ✅                     |

### Linear Regression

```text id="f3m8q2"
Displacement
     ↓
Linear Model
     ↓
Straight-line prediction
     ↓
MPG
```

### Polynomial Regression

```text id="w5k2n7"
Displacement
     ↓
Polynomial Transformation
     ↓
X + X²
     ↓
Linear Model
     ↓
Curved prediction
     ↓
MPG
```

## 🎯 Objective

The main objective of this project is to understand how **polynomial features can improve a regression model when the relationship between the input and target is nonlinear**.

By comparing Linear Regression with Degree-2 Polynomial Regression, the project demonstrates how model complexity can affect predictive performance.

## 💡 Key Learning

This project demonstrates that:

1. Linear Regression models a straight-line relationship.
2. Polynomial Regression can capture nonlinear relationships.
3. Polynomial Regression of degree 2 adds a squared feature.
4. MSE measures prediction error, where lower values are better.
5. R² measures the proportion of variance explained by the model, where higher values are generally better.
6. A more complex model is not automatically better; its performance should be evaluated on unseen test data.
7. Polynomial degree can be experimented with to find an appropriate balance between model flexibility and overfitting.

## 🚀 Possible Improvements

The project can be extended by:

* Testing polynomial degrees such as 3, 4, and 5.
* Comparing MSE and R² across different polynomial degrees.
* Plotting all models on the same graph.
* Using all available Auto MPG features instead of only displacement.
* Adding horsepower, weight, acceleration, and model year as predictors.
* Using cross-validation to select the best polynomial degree.
* Comparing Polynomial Regression with Ridge and Lasso Regression.
* Adding RMSE and MAE as additional evaluation metrics.
* Investigating whether higher-degree polynomial models overfit the training data.

## 📜 License

This project is intended for educational purposes and for demonstrating **Linear Regression, Polynomial Regression, model evaluation, and nonlinear regression relationships**.
