# numpy-ml-from-scratch

Classic machine learning models written from scratch with NumPy, to
understand what libraries like scikit-learn do. Each model is checked
against scikit-learn.

## Models

| Model | Status      | Check                                                      |
| --- |-------------|------------------------------------------------------------|
| Linear regression (gradient descent) | Done        | Matches `np.polyfit`                                       |
| Logistic regression (gradient descent) | Done        | Compared with scikit-learn                                 |
| Decision tree | Done        | Decision tree with Gini split, tested against scikit-learn |
| k-means | In progress |                                                            |

## How it works (you can find more insights in the notes section in the directory of my repo)

- **Linear regression:** fits `y = w*x + b` by minimising mean squared error
  with gradient descent.
- **Logistic regression:** same loop, but the output goes through a sigmoid
  and the loss is binary cross-entropy.
- **Decision Tree:** splits the data again and again on a threshold, choosing
  the split with the lowest weighted Gini impurity, until a node is pure or
  the depth limit is reached. Each leaf predicts the majority class

## Results

1. On synthetic data, logistic regression reaches about 87.5% accuracy, the
same as scikit-learn. 
2. My decison tree makes the same prediction as scikit-learn for every point at every
depth, and picks the same first split with the same score. The thresholds differ only 
around the 8th decimal place, because scikit-learn stores thresholds at lower precision.

## What I learned
Linear Regression
- Where a gradient comes from, and why `dw = mean(error * x)`.
- Too large a learning rate stops the model settling.
Logistic Regression 
- `log(0)` gives `nan`, so the loss needs `np.clip`.
- With perfectly separable data, the weights keep growing, because no best
  finite answer exists.
Decision Tree 
- Training accuracy rises with depth (0.90 at depth 1, 0.94 at depth 5).
  That is overfitting risk, not proof of quality, because I measured it on
  the data the tree was trained on.
- One split can't separate alternating labels (best score about 0.43 vs
  0.5 worst case), so a tree has to split many times to fit them.



## Run it

    pip install numpy scikit-learn matplotlib
    python linear_regression.py
    python logistic_regression.py
