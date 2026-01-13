# Práctica 4: Regresión Logística Multi-Clase y R.N
### Autor: Rubén Martín González
### Versión 1.0
### Fecha: 27-2-2024


import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pandas as pd

# Load data from https://www.openml.org/
dataset = "mnist_784"
X, y = fetch_openml(dataset, version=1, return_X_y=True, as_frame=False, parser="pandas")
X = X / 255.0  # Escalar los datos entre 0 y 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000, shuffle=False)

print('X_train.shape:', X_train.shape)
print('y_train.shape:', y_train.shape)
print('X_test.shape:', X_test.shape)
print('y_test.shape:', y_test.shape)

#1. Curvas de aprendizaje
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold,LearningCurveDisplay,learning_curve


train_sizes = np.linspace(0.1, 1.0, 10)


clf = LogisticRegression(solver='saga',max_iter=1000,penalty=None,tol=1e-2)


display=LearningCurveDisplay.from_estimator(clf, X_train, y_train,train_sizes=train_sizes,cv=StratifiedKFold(n_splits=2),scoring="accuracy",n_jobs=-1,verbose=1)


plt.show()


#2.Regresion logística 
#Con l2
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegressionCV
import matplotlib.pyplot as plt


list_C=[1e-6,1e-5,1e-4,1e-3,1e-2,1e-2,1e-1,1e+1,1e+2,1e+3,1e+4,1e+5,1e+6]


clf = LogisticRegressionCV(Cs=list_C,solver='saga',cv=2,penalty='l2',scoring="accuracy",max_iter=1000,n_jobs=-1,verbose=1,tol=1e-2)


clf.fit(X_train,y_train)


y_pred1=clf.predict(X_train)
y_pred2=clf.predict(X_test)


accuracy_train=accuracy_score(y_train,y_pred1)
accuracy_test=accuracy_score(y_test,y_pred2)


print("Accuracy train: ",accuracy_train)
print("Accuracy test: ",accuracy_test)
print("El mejor C es ", clf.C_[0])

df=pd.DataFrame(columns=["Accuracy Train","Accuracy Test"])

nueva_fila=pd.DataFrame({"Accuracy Train":[accuracy_train],"Accuracy Test":[accuracy_test]},index=["Regresion Logistica con l2"])
df=pd.concat([df,nueva_fila])


#Con l1
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.linear_model import LogisticRegressionCV
import matplotlib.pyplot as plt
import seaborn as sns


list_C=[1e-6,1e-5,1e-4,1e-3,1e-2,1e-2,1e-1,1e+1,1e+2,1e+3,1e+4,1e+5,1e+6]


clf = LogisticRegressionCV(Cs=list_C,solver='saga',cv=2,penalty='l1',scoring="accuracy",max_iter=1000,n_jobs=-1,verbose=1,tol=1e-2)


clf.fit(X_train,y_train)


y_pred1=clf.predict(X_train)
y_pred2=clf.predict(X_test)


accuracy_train=accuracy_score(y_train,y_pred1)
accuracy_test=accuracy_score(y_test,y_pred2)


print("Accuracy train: ",accuracy_train)
print("Accuracy test: ",accuracy_test)
print("El mejor C es ", clf.C_[0])


conf_matrix = confusion_matrix(y_test, y_pred2)


plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Clases Predecidas")
plt.ylabel("Clases Reales")
plt.title("Matriz de confusion")
plt.show()

nueva_fila=pd.DataFrame({"Accuracy Train":[accuracy_train],"Accuracy Test":[accuracy_test]},index=["Regresion Logistica con l1"])
df=pd.concat([df,nueva_fila])

#3.Perceptron sin capa oculta
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier




mlp_classifier = MLPClassifier(hidden_layer_sizes=(), max_iter=1000,verbose=1)


mlp_classifier.fit(X_train,y_train)


y_pred1=mlp_classifier.predict(X_train)
y_pred2=mlp_classifier.predict(X_test)


accuracy_train=accuracy_score(y_train,y_pred1)
accuracy_test=accuracy_score(y_test,y_pred2)


print("Accuracy train: ",accuracy_train)
print("Accuracy test: ",accuracy_test)

nueva_fila=pd.DataFrame({"Accuracy Train":[accuracy_train],"Accuracy Test":[accuracy_test]},index=["Perceptron sin capa oculta"])
df=pd.concat([df,nueva_fila])

#4.Perceptron multicapa
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier




mlp_classifier = MLPClassifier(hidden_layer_sizes=(1000,),tol=1e-6, max_iter=1000,verbose=1)


mlp_classifier.fit(X_train,y_train)


y_pred1=mlp_classifier.predict(X_train)
y_pred2=mlp_classifier.predict(X_test)


accuracy_train=accuracy_score(y_train,y_pred1)
accuracy_test=accuracy_score(y_test,y_pred2)


print("Accuracy train: ",accuracy_train)
print("Accuracy test: ",accuracy_test)

nueva_fila=pd.DataFrame({"Accuracy Train":[accuracy_train],"Accuracy Test":[accuracy_test]},index=["Perceptron multicapa"])
df=pd.concat([df,nueva_fila])

df.to_csv('Resultados.txt', sep='\t', index=False)