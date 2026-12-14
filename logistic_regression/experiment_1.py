# here we are lokking at the case of log(0) in the loss function
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.array([40.0, -40.0])      # very confident scores
y = np.array([1.0, 0.0])         # and both are correct

p = sigmoid(z)
print(p)
loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
print('loss without a guard:', loss)

p_safe = np.clip(p, 1e-9, 1 - 1e-9)
loss = -(y * np.log(p_safe) + (1 - y) * np.log(1 - p_safe)).mean()
print('loss with the guard:', loss)