prediction: i think its linear regression for classification it just adds a sigmoid 
correction: Models LOG-ODDS of class membership. Sigmoid squashes to [0,1] probabilities. Key: gives CALIBRATED probabilities,
not just classifications. Threshold selection is a BUSINESS decision. Fails with class imbalance and unrelated features.

1. The sigmoid turns any z into a number between 0 and 1. Predict class 1 when p > 0.5, which is the same as z > 0. The line 
where z = 0 is the decision boundary.

2. The Loss (Binary Cross Entropy) It punishes confident wrong answers heavily. If the true class is 1 and you say p = 0.01, 
log(0.01) is very negative and the loss is large. Squared error is a poor choice here because it gives weak, awkward gradients with a sigmoid.


Faliure modes 

1. why was it invented 
Verhulst 1838 (population growth), Cox 1958. Pain: Linear Regression outputs unbounded numbers; classification needs probabilities [0,1]. 
Logistic function naturally bounds outputs.
2. what assumptions it quietly makes 
Linear decision boundary • Independence • No multicollinearity • Large sample relative to features • No extreme class imbalance
3. where does it fail silently 
Probability calibration drift • Threshold from test set doesn't match production • Class imbalance making accuracy misleading 
(99% by predicting majority) • Feature scaling affecting convergence
4. what can replace it when it breaks?
Non-linear boundaries → SVM/trees • Calibration → Platt scaling, isotonic regression • Imbalance → SMOTE, class weighting 
• Multi-class → One-vs-Rest or softmax

prediction on the working of code (break step) 
1. the w will it be positive or negative , i think w is the slope and it will be positive, i was right here 
2. at 5000 steps we get w = 1.15 , b = - 5.95 and scikit learns logistic regression gives w = 1.17 , b = -6.07 , both give accuracy 
of 87.5 % , They differ slightly because gradient descent hasn't fully converged after 5000 steps.
3. after 10_000, steps we see the values move closer in the raw model nad for the scikit learns logistic regression
the model gave w = 1.171 , b = -6.06 scikit learn gave w = 1.173 , b = -6.07, both gave same accuracy of 87.5 %
4. Set lr = 5 and see what happens. i think gradient descent will not be able to find the minima to fit the line 
so for 10_000 steps we see loss of 1.08 , w = 8.699 , b = -32.17 compared to above values of w and b in scikit learn we
see the values are not settling so i was right here. 
5. Think about log(0). If p ever becomes exactly 0 or 1, you get nan. How would you guard against it? (experiment 1)
Why: the sigmoid of 40 is so close to 1 that the computer rounds it to exactly 1.0. Then 1 - p is 0, and np.log(0) is -inf. 
The loss formula multiplies that by (1 - y), which is also 0, and 0 * -inf is nan. In real training this can happen when the 
weights grow large, for example with a very big learning rate. Once the loss is nan, it stays nan. 
The guard: keep p away from exactly 0 and 1 before taking the logs. Use np.clip
6. chnaging only the labels in (experiment 2) i have noe clue whst will happen , 
what we see is the that accuracy increase dramatically to wards 99.5 % but this is not a finite optimum if you increse the number of steps 
the value of w will keep on rising i.e. "no finite optimum when the classes are perfectly separable".

Why: to push the loss toward zero, the model needs to be more and more confident, so it makes the sigmoid steeper. 
A steeper sigmoid needs a larger w. When the data has no overlap, there is no best finite w. A bigger one is always slightly 
better, so gradient descent never reaches a bottom. On real data, with noise and overlap, the loss has a true minimum and w settles, as in your earlier run.

Why it matters in practice:

a. Perfectly separable data is a warning sign. It often means a feature leaks the label, or the dataset is too small.
b. The huge weights make the model overconfident and fragile.
c. This is the reason libraries add regularisation, a penalty on large weights. It's also why scikit-learn applies it 
by default, and why you used C=1e6 to switch it off for your comparison.