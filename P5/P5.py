import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# Load data from https://www.openml.org/
dataset = "mnist_784"
X, y = fetch_openml(dataset, version=1, return_X_y=True, as_frame=False, parser="pandas")
X = X / 255.0  # Escalar los datos entre 0 y 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000, shuffle=False)

print('X_train.shape:', X_train.shape)
print('y_train.shape:', y_train.shape)
print('X_test.shape:', X_test.shape)
print('y_test.shape:', y_test.shape)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support

from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

clf = QuadraticDiscriminantAnalysis(tol=1e-1)

alphas = [1e-9,1e-8,1e-7,1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1,1, 1e+1, 1e+2]
param_grid = {'reg_param': alphas}

grid = GridSearchCV(clf, param_grid, scoring="accuracy", cv=2, return_train_score=True,n_jobs=-1,verbose=1).fit(X_train, y_train)

best_reg = grid.best_params_['reg_param']
print("El mejor valor de regularizacion es: ",best_reg)

plt.plot(alphas, grid.cv_results_["mean_test_score"],marker='o', linestyle='-',color='blue',label='Datos validacion')
plt.plot(alphas, grid.cv_results_["mean_train_score"],marker='o', linestyle='-',color='red',label='Datos train')
plt.xscale('log')
plt.xlabel('reg_param')
plt.ylabel('Accuracy')
plt.title('Accuracy segun shrinkage')
plt.legend(loc='lower left')
plt.show()