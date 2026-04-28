import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = datasets.load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

def dis(a, b, p=2):
    return np.sum(np.abs(a - b) ** p) ** (1 / p)

def knn_predict(X_train, y_train, test_pt, k=5, p=2):
    distances = []
    for i in range(len(X_train)):
        d = dis(test_pt, X_train[i], p)
        distances.append((d, y_train[i]))
    distances.sort(key=lambda x: x[0])
    neighbors = distances[:k]
    count = {}
    for _, label in neighbors:
        count[label] = count.get(label, 0) + 1
    return max(count, key=count.get)

X_train, X_test, y_train, y_test = train_test_split(X.values, y.values, test_size=0.25, random_state=1)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

k = 5
correct = 0
wrong = 0

for i in range(len(X_test)):
    pred = knn_predict(X_train, y_train, X_test[i], k)
    actual = y_test[i]
    if pred == actual:
        correct += 1
        print(f"Correct: Predicted={pred}, Actual={actual}")
    else:
        wrong += 1
        print(f"Wrong: Predicted={pred}, Actual={actual}")

accuracy = correct / len(X_test)

print("\nTotal Correct:", correct)
print("Total Wrong:", wrong)
print("Accuracy:", accuracy)
import matplotlib.pyplot as plt

accuracies = []

k_values = range(1, 21)

for k in k_values:
    correct = 0
    for i in range(len(X_test)):
        pred = knn_predict(X_train, y_train, X_test[i], k)
        if pred == y_test[i]:
            correct += 1
    acc = correct / len(X_test)
    accuracies.append(acc)

plt.figure()
plt.plot(k_values, accuracies, marker='o')
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs k")
plt.grid()
plt.savefig("results/knn_accuracy.png", dpi=300)
plt.show()