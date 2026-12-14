# here we Change only the labels and keep everything else in your loop the same:

import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 200)
y = (x > 5).astype(float)     # no noise: class 1 exactly when x is above 5

def sigmoid(z):
    return  1 / (1 + np.exp(-z))

w, b = 0.0, 0.0
lr = 0.1

for step in range(50001):
    z = w * x + b
    p = sigmoid(z)
    error = p - y
    p_safe = np.clip(p, 1e-9, 1 - 1e-9)
    loss = -(y * np.log(p_safe) + (1 - y) * np.log(1 - p_safe)).mean()
    dw = (error * x).mean()
    db = (error).mean()
    w = w - lr * dw
    b = b - lr * db
    if step % 5000 == 0:
        print(step, loss, w, b)

boundary = -b / w
print(f"decision boundary = -b / w = {boundary} " )

accuracy = ((sigmoid(w * x + b) > 0.5) == y).mean()
print('accuracy', accuracy)

model  = LogisticRegression(C=1e6)  #C=1e6: scikit-learn adds regularisation by default, which shrinks the weights.
                                    # A very large C switches that effect off, so the result is comparable with your plain loop.
model.fit(x.reshape(-1, 1), y)       # sklearn wants x as a 2D array: 200 rows, 1 column

print('sklearn w:', model.coef_[0][0])
print('sklearn b:', model.intercept_[0])
print('sklearn accuracy:', model.score(x.reshape(-1, 1), y))