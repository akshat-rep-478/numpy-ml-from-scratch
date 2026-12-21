# decision Tree Gini Impurity and best split on one feature
import numpy as np

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1 - np.sum(p ** 2)

def split_score(x, y, threshold):
    left = y[x <= threshold]
    right = y[x > threshold]
    n = len(y)
    return (len(left) / n) * gini(left) + (len(right) / n) * gini(right)

def best_split(x, y):
    values = np.unique(x)                       # already sorted
    thresholds = (values[:-1] + values[1:]) / 2
    best_t, best_score = None, float("inf")
    for t in thresholds:
        score = split_score(x,y,t)
        print(t, score)
        if score < best_score:
            best_score = score
            best_t = t
    return best_t, best_score

x = np.array([1, 2, 3, 4, 5, 6, 7, 8])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
print(best_split(x, y))      # predict the threshold and score first