# Polynomial_Regression
Understanding polynomial regression algorithm of machine learning along with its implementation.

The Core Concept: What is Polynomial Regression?

Imagine your data looks like a curve, not a straight line.

A simple linear regression model (Y = b_0 + b_1X_1) will fail, drawing a line that cuts through the curve and has a very high error.

**The "Trick":** Polynomial Regression *engineers* new features by taking the original feature (X_1) and raising it to higher powers (X_1^2, X_1^3, etc.).

Then, it feeds these new features into a **Multiple Linear Regression** model.

  * **Original Feature:** X_1
  * **Engineered Features (e.g., degree=2):** X_1 and X_1^2

The equation the model *actually* fits is:
Y = b_0 + b_1X_1 + b_2(X_1^2)

To the `LinearRegression` algorithm, this is just a standard multiple linear regression problem with two features: `Feature_A` (which is X_1) and `Feature_B` (which is X_1^2). The model doesn't "know" they came from the same source. By finding the best coefficients (b_0, b_1, b_2), it can fit a quadratic curve (a parabola) to your data.

If you use `degree=3`, your new features are X_1, X_1^2, X_1^3, and the model fits:
Y = b_0 + b_1X_1 + b_2(X_1^2) + b_3(X_1^3)

This allows it to fit more complex "S" shaped curves.

The Big Problem: **Overfitting**

This is the **single most important challenge** with polynomial regression.

The "degree" of the polynomial is a hyperparameter you choose.

  * **Low Degree (e.g., 1):** `Underfitting`. The model is too simple (a straight line) and can't capture the curve.
  * **High Degree (e.g., 20):** `Overfitting`. The model is *too* flexible. It will try to "hit" every single data point in your training set by creating an extremely "wiggly" curve. This model will have a low training error but will fail *miserably* on new, unseen data because it has just memorized the noise, not the underlying pattern.

This visual perfectly captures the problem:

  * The **blue line** (degree 1) is underfitting.
  * The **green line** (degree 3) looks "just right."
  * The **red line** (degree 15) is wildly overfitting.

**Your goal is to find the "just right" model.**

##Avoiding Overfitting with Regularization (The "Hero")

This directly answers your question. If a high-degree polynomial overfits by creating a "wiggly" line, then...


**Regularization** is the solution. It's a technique that **penalizes the model for having large coefficients.** It adds a "penalty term" to the loss function (the OLS error) that the model is trying to minimize.

Think of it as telling the model:

> "Find the coefficients that best fit the data, BUT... you will be penalized for every coefficient that is 'too big.' Try to keep them small and simple."

This forces the model to find a *smoother* curve, even at a high degree, which prevents overfitting.

The two most common types are:

  * **Ridge Regression (L2 Regularization):** This is the most common and effective type for this problem. It penalizes the *sum of the squares* of the coefficients.
  * **Lasso Regression (L1 Regularization):** Penalizes the *sum of the absolute values* of the coefficients. A key difference is that Lasso can shrink some coefficients all the way to *zero*, effectively doing feature selection.
