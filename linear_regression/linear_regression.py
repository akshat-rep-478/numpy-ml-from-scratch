import numpy as np
#import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 100)
y = 3 * x + 5 + rng.normal(0, 1, 100)   # true w = 3, true b = 5, plus noise

w, b = 0.0, 0.0 # w : slope b : intercept
lr = 0.01

for step in range(1000):
    y_hat = w * x + b
    error = y_hat - y
    loss = (error**2).mean()
    dw = 2*(error*x).mean()
    db = 2 * (error).mean()
    w = w - lr * dw
    b = b - lr * db
    if step % 100 == 0:
        print(step, loss, w, b)

print(np.polyfit(x,y,1))

# plt.scatter(x,y)
# plt.show()

print(x[:5],y[:5])

