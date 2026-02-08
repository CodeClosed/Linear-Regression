# Salary Prediction using Simple Linear Regression

## 🚀 Overview
In an era where code can be generated in a minute, understanding the underlying theory of Machine Learning is what separates a coder from an engineer. This project implements a **Simple Linear Regression** model to predict salaries based on years of experience, emphasizing mathematical validation over automated generation.

## 🧠 The "Why" Behind the Code
While the implementation uses `Scikit-Learn`, the project is grounded in the following core ML principles:

* **Hypothesis Function:** $h_{\theta}(x) = \beta_0 + \beta_1x$
* **Cost Function:** Utilizes **Mean Squared Error (MSE)** to quantify prediction accuracy.
* **Optimization:** Implements the **Least Squares Method** to minimize the sum of squared residuals.
* **Generalization:** Employs a **Train-Test Split (80/20)** to ensure the model performs on unseen data, avoiding the pitfalls of overfitting.

## 🛠️ Tech Stack & Tools
- **Language:** Python
- **Libraries:** Pandas (Data Handling), NumPy (Numerical Analysis), Matplotlib (Visualization), Scikit-Learn (ML Framework)
- **Dataset:** [Kaggle Salary Dataset](https://www.kaggle.com/)

## 📊 Key Features
1.  **Exploratory Data Analysis (EDA):** Visualizing the relationship between experience and salary.
2.  **Model Training:** Training on 80% of the dataset to find the optimal slope ($m$) and intercept ($b$).
3.  **Performance Metrics:** Evaluated using the **R-squared ($R^2$) Score** to measure the variance captured by the model.
4.  **Visual Audit:** Plotting the "Best Fit Line" against test data to visually verify the model's predictive power.



## 🧪 Implementation Snippet
```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Splitting data to test generalization
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training the model
model = LinearRegression()
model.fit(X_train, y_train)
