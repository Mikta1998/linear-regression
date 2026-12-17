import numpy as np



LEARNING_RATE = 0.001



def mean_squared_error(y_true, y_pred):
    mse = np.sum((y_true - y_pred)**2) / len(y_true)

    return mse



def calculate_slope_gradient(x_values, y_true, m, b):
    gradient_sum = np.sum(-2 * x_values * (y_true - m * x_values - b))
    gradient_mean = gradient_sum / len(y_true)

    return gradient_mean



def calculate_intercept_gradient(x_values, y_true, m, b):
    gradient_sum = np.sum((-2*(y_true - m * x_values - b)))
    gradient_mean = gradient_sum / len(y_true)

    return gradient_mean



def update_slope(x_values, y_true, m, b, learning_rate=LEARNING_RATE):
    slope_gradient = calculate_slope_gradient(x_values, y_true, m, b)
    m = m - learning_rate * slope_gradient

    return m



def update_intercept(x_values, y_true, m, b, learning_rate=LEARNING_RATE):
    intercept_gradient = calculate_intercept_gradient(x_values, y_true, m, b)
    b = b - learning_rate * intercept_gradient

    return b