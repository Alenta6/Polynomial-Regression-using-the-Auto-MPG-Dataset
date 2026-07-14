import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
auto_mpg = fetch_ucirepo(id=9)
X_data = auto_mpg.data.features
y_data = auto_mpg.data.targets
df = pd.concat([X_data, y_data], axis=1)
df.dropna(inplace=True)
X = df[["displacement"]]
y = df["mpg"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
linear_model = LinearRegression()
linear_model.fit(
    X_train,
    y_train
)
linear_prediction = linear_model.predict(
    X_test
)
poly = PolynomialFeatures(
    degree=2
)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
poly_model = LinearRegression()
poly_model.fit(
    X_train_poly,
    y_train
)
poly_prediction = poly_model.predict(
    X_test_poly
)
linear_mse = mean_squared_error(
    y_test,
    linear_prediction
)
linear_r2 = r2_score(
    y_test,
    linear_prediction
)
poly_mse = mean_squared_error(
    y_test,
    poly_prediction
)
poly_r2 = r2_score(
    y_test,
    poly_prediction
)
print("\n====== Linear Regression ======")
print("MSE :", round(linear_mse, 3))
print("R2 Score :", round(linear_r2, 3))
print("\n==== Polynomial Regression ====")
print("MSE :", round(poly_mse, 3))
print("R2 Score :", round(poly_r2, 3))
x_range = np.linspace(
    X["displacement"].min(),
    X["displacement"].max(),
    300
).reshape(-1, 1)
x_range_df = pd.DataFrame(
    x_range,
    columns=["displacement"]
)
plt.figure(figsize=(8,5))
plt.scatter(
    X,
    y,
    color="blue",
    label="Actual Data"
)
plt.plot(
    x_range,
    linear_model.predict(x_range_df),
    color="red",
    linewidth=2,
    label="Linear Regression Fit"
)
plt.text(
    0.65,
    0.95,
    f"MSE = {linear_mse:.3f}\nR² Score = {linear_r2:.3f}",
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment="top"
)
plt.xlabel("Engine Displacement")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Linear Regression - MPG Prediction")
plt.legend()
plt.grid(True)
plt.show()
plt.figure(figsize=(8,5))
plt.scatter(
    X,
    y,
    color="blue",
    label="Actual Data"
)
plt.plot(
    x_range,
    poly_model.predict(
        poly.transform(x_range_df)
    ),
    color="green",
    linewidth=3,
    label="Polynomial Regression Fit"
)
plt.text(
    0.65,
    0.95,
    f"MSE = {poly_mse:.3f}\nR² Score = {poly_r2:.3f}",
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment="top"
)
plt.xlabel("Engine Displacement")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Polynomial Regression (Degree 2) - MPG Prediction")
plt.legend()
plt.grid(True)
plt.show()
print("\n====== Model Comparison ======")
if poly_mse < linear_mse:
    print("Polynomial Regression gives lower MSE")
else:
    print("Linear Regression gives lower MSE")
if poly_r2 > linear_r2:
    print("Polynomial Regression gives higher R2 Score")
else:
    print("Linear Regression gives higher R2 Score")