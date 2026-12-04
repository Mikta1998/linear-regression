# Linear Regression from Scratch

I built simple linear regression from scratch in Python to understand how gradient descent learns the slope and intercept of a line. This project includes two implementations of the same model: one organized around functions and one using a `LinearRegression` class.

Both versions calculate predictions, loss, and gradients using Python loops. The function-based example uses NumPy to generate sample data, and both examples use Matplotlib for visualization.

## How it works

1. Initialize the slope (`m`) and intercept (`b`) to zero.
2. Predict a target value for each input using `y = m * x + b`.
3. Measure the prediction error using mean squared error (MSE).
4. Average the slope and intercept gradients across all training samples.
5. Update both parameters using batch gradient descent and repeat.

## Implementations

| Version | Training data | Learning rate | Updates |
| --- | --- | --- | --- |
| Function-based | 10 randomly generated inputs with targets based on `y = 5x + 10` plus Gaussian noise | `0.001` | 100 |
| Object-oriented | 5 fixed input–target pairs | `0.01` | 20 |

### Object-oriented example

The `LinearRegression` class stores the model parameters and training history. Use `fit()` to train the model and `predict()` to estimate a target for a new input. Pass a one-element list to `predict()`.

```python
x = [1, 2, 3, 4, 5]
y = [10, 25, 32, 47, 45]

model = LinearRegression()
model.fit(x, y, iterations=20)

prediction = model.predict([6])
print(prediction)
```

## What the plots show

The plots show the training data, how the fitted line changes across iterations, and how the training MSE changes over time. Both versions record the slope, intercept, loss, and predictions so you can inspect how the model changes during training.