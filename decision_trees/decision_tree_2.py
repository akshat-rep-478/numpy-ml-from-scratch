# decison tree : recursion and depth limit tested against scikit learn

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
        #print(t, score)
        if score < best_score:
            best_score = score
            best_t = t
    return best_t, best_score

def majority(y):
    vals, counts = np.unique(y, return_counts=True)
    return vals[np.argmax(counts)]

def build_tree(x, y, depth=0, max_depth=3):
    # 1. base case: stop and make a leaf
    if gini(y) == 0 or depth == max_depth or len(np.unique(x)) == 1:
        return {"leaf": True, "pred": majority(y)}

    # 2. otherwise: find the best split and divide the rows
    t, _ = best_split(x, y)
    mask = x <= t

    # 3. recursive case: build a subtree on each side
    return {
        "leaf": False,
        "threshold": t,
        "left":  build_tree(x[mask],  y[mask],  depth + 1, max_depth),
        "right": build_tree(x[~mask], y[~mask], depth + 1, max_depth),
    }

def predict_one(tree, x):
    while not tree["leaf"]:
        tree = tree["left"] if x <= tree["threshold"] else tree["right"]
    return tree["pred"]

# sklearn test
if __name__ == "__main__":
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 200)
    y = (x + rng.normal(0, 1.5, 200) > 5).astype(int)

    print(best_split(x, y))

    for d in [1, 2, 3, 5]:
        tree = build_tree(x, y, max_depth=d)
        mine = np.array([predict_one(tree, v) for v in x])

        sk = DecisionTreeClassifier(max_depth=d, random_state=0)
        sk.fit(x.reshape(-1, 1), y)
        theirs = sk.predict(x.reshape(-1, 1))

        print(d, "agree:", (mine == theirs).mean(),
              "my acc:", (mine == y).mean(),
              "sk acc:", (theirs == y).mean())




    sk = DecisionTreeClassifier(max_depth=1, random_state=0)
    sk.fit(x.reshape(-1, 1), y)

    sk_tree = sk.tree_
    left, right = sk_tree.children_left[0], sk_tree.children_right[0]
    n = sk_tree.n_node_samples

    sk_threshold = sk_tree.threshold[0]
    sk_score = (n[left] * sk_tree.impurity[left] + n[right] * sk_tree.impurity[right]) / n[0]
    print("sklearn:", sk_threshold, sk_score)
    print("mine:   ", best_split(x, y))