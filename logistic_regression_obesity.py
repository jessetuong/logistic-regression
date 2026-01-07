from __future__ import division, print_function, unicode_literals
from sklearn.model_selection import train_test_split
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd

# Clean data
df = pd.read_csv("obesity_data.csv")
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()
df = df[(df["Weight"] > 0)]
df = df[["Weight", "ObesityCategory"]]
df["ObesityCategory"] = (df["ObesityCategory"] == "Obese").astype(int)
df.to_csv("obesity_data_clean.csv", index=True)

# convert to numpy
X = df["Weight"].to_numpy().reshape(-1,1)
y = df["ObesityCategory"].to_numpy().reshape(-1,1)

# standardize weight

mean = X.mean()
std = X.std()

X = (X - mean) / std


# Split train and test datasets 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# add bias column to TRAIN set
X_train_bias = np.hstack((np.ones((X_train.shape[0], 1)), X_train))

X_train_bias = X_train_bias.T
y_train = y_train.reshape(1, -1)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_sigmoid_regression(X, y, w_init, eta, tol = 1e-4, max_count = 10000):
    w = [w_init]
    N = X.shape[1]
    d = X.shape[0]
    count = 0
    check_w_after = 20

    while count < max_count:
        mix_id = np.random.permutation(N)

        for i in mix_id:
            xi = X[:, i].reshape(d, 1)
            yi = y[0, i]
            zi = sigmoid(np.dot(w[-1].T, xi))
            w_new = w[-1] + eta * (yi - zi) * xi
            count += 1

            if count % check_w_after == 0:
                if np.linalg.norm(w_new - w[-check_w_after]) < tol:
                    return w

            w.append(w_new)

    return w

eta = 0.05
d = X_train_bias.shape[0]
w_init = np.random.randn(d, 1)

w = logistic_sigmoid_regression(X_train_bias, y_train, w_init, eta)
w_final = w[-1]
print("Weights:", w_final)


# ---------- TEST ----------

X_test_bias = np.hstack((np.ones((X_test.shape[0], 1)), X_test))

probs = sigmoid(np.dot(X_test_bias, w_final))

y_pred = (probs >= 0.5).astype(int)

accuracy = (y_pred == y_test).mean()

print("Accuracy:", accuracy)

plt.scatter(X_train, y_train)
xline = np.linspace(min(X), max(X), 100)
w0 = w_final[0, 0]
w1 = w_final[1, 0]

yline = sigmoid(w0 + w1 * xline)
print(yline.min(), yline.max())

plt.plot(xline, yline)
plt.xlabel("Weight")
plt.ylabel("Probability of Obesity")
plt.show()