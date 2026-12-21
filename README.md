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

## Results

On synthetic data, logistic regression reaches about 87.5% accuracy, the
same as scikit-learn. 

## What I learned

- Where a gradient comes from, and why `dw = mean(error * x)`.
- Too large a learning rate stops the model settling.
- `log(0)` gives `nan`, so the loss needs `np.clip`.
- With perfectly separable data, the weights keep growing, because no best
  finite answer exists.

## Where it fails

- Needs a sensible learning rate and, on real data, scaled features.
- Single feature only so far.

## Run it

    pip install numpy scikit-learn matplotlib
    python linear_regression.py
    python logistic_regression.py
