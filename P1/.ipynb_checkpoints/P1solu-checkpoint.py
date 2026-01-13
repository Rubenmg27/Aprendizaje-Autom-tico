#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Solución P1: Regresión lineal de precios de pisos

@author: Juan D. Tardós
@date: Jan 17, 2024
@version: 1.0

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn

plt.close('all')

# Leer los ficheros de datos y pasarlos a matrices de numpy
pisos_train = pd.read_csv('PisosTrain.csv', sep = ";")
x1_train = pisos_train["m2"].to_numpy().reshape(-1, 1)
x2_train = pisos_train["Habitaciones"].to_numpy().reshape(-1, 1)
y_train  = pisos_train["Precio"].to_numpy()

pisos_test  = pd.read_csv('PisosTest.csv',  sep = ";")
x1_test = pisos_test["m2"].to_numpy().reshape(-1, 1)
x2_test = pisos_test["Habitaciones"].to_numpy().reshape(-1, 1)
y_test  = pisos_test["Precio"].to_numpy()

# Mostrar los datos de entrenamiento
seaborn.pairplot(pisos_train)
plt.show()

# Ejemplo de dibujo de un atributo y una prediccion inventada
x1_grid = np.linspace(np.min(x1_train), np.max(x1_train), 100).reshape(-1, 1)
y_grid_pred = x1_grid *1000 + 2000  # Prediccion inventada

plt.figure()
plt.plot(x1_train, y_train, 'bx', label='Train')
plt.plot(x1_test, y_test,  'rx', label='Test')
plt.plot(x1_grid, y_grid_pred, 'k-', label='Pred_Bad')
plt.xlabel('Superficie (m2)')
plt.ylabel('Precio (Euros)')
plt.legend()
plt.grid()
plt.show()

# ----------------------- Solución ---------------------------------------------
# -------------------- Función para evaluar los modelos ------------------------
results = pd.DataFrame()  # Variable global con la tabla de resultados
def ToResults(method_name, y_train, y_train_pred, y_test, y_test_pred):
    global results
    res2 = pd.DataFrame(
    {"Método": method_name,
     "RMSE_train":  [mean_squared_error(y_train, y_train_pred, squared = False)],
     "R2_train"  :  [r2_score(y_train, y_train_pred)],
     "RMSE_test" :  [mean_squared_error(y_test, y_test_pred, squared = False)],
     "R2_test"   :  [r2_score(y_test, y_test_pred)],
     })
    results = pd.concat([results, res2], ignore_index=True)
    print(res2)
    #return(res)

print('\n------------------ Regresión con 1 Atributo ---------------------------')
from sklearn import linear_model
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, SGDRegressor, HuberRegressor
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor


regr = linear_model.LinearRegression()
regr.fit(x1_train, y_train)

ToResults("LinearRegression_1D", y_train, regr.predict(x1_train), y_test, regr.predict(x1_test))

# The coefficients
print("w_0       : " , regr.intercept_)
print("w_1 .. w_D: " , regr.coef_)

plt.plot(x1_grid, regr.predict(x1_grid), 'r-', label='Pred_OK')
plt.legend()
plt.show()

print('\n------------------ Regresión con 2 Atributos ---------------------------')

X_train = np.c_[x1_train, x2_train]
X_test  = np.c_[x1_test, x2_test]


print('\n------------------ Escalando los datos ---------------------------')
scaler = StandardScaler()
#scaler = MaxAbsScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)
y_train_pred = regr.predict(X_train)
y_test_pred = regr.predict(X_test)

ToResults("LinearRegression_2D", y_train, y_train_pred, y_test, y_test_pred)

# The coefficients
print("w_0       : " , regr.intercept_)
print("w_1 .. w_D: " , regr.coef_)

plt.figure()
plt.plot(y_train, y_train_pred, 'bx', label='Train')
plt.plot(y_test, y_test_pred,  'rx', label='Test')
plt.plot([np.min(y_train), np.max(y_train)], [np.min(y_train), np.max(y_train)], 'k:')
plt.xlabel('Precio Real (Euros)')
plt.ylabel('Precio Predicho (Euros)')
plt.legend()
plt.grid()
plt.show()

print('\n------------------ Regresión con 2 Atributos SGD ---------------------------')

regr = make_pipeline(StandardScaler(),
                     SGDRegressor(loss='squared_error', penalty = None, verbose = 0))

regr.fit(X_train, y_train)
y_train_pred = regr.predict(X_train)
y_test_pred = regr.predict(X_test)
ToResults("SGDRegressor_L2_Loss", y_train, y_train_pred, y_test, y_test_pred)

print('\n------------------ Regresión con 2 Atributos SGD + Huber ---------------------------')

regr = SGDRegressor(loss='huber', epsilon = 4e4, penalty = None, max_iter = 10000, verbose = 0)

regr.fit(X_train, y_train)
y_train_pred = regr.predict(X_train)
y_test_pred = regr.predict(X_test)
ToResults("SGDRegressor_Huber", y_train, y_train_pred, y_test, y_test_pred)

print('\n------------------ Regresión con 2 Atributos HuberRegressor ---------------------------')

regr = HuberRegressor( max_iter = 10000, alpha = 0)

regr.fit(X_train, y_train)
y_train_pred = regr.predict(X_train)
y_test_pred = regr.predict(X_test)
ToResults("HuberRegressor", y_train, y_train_pred, y_test, y_test_pred)

plt.plot(y_train, y_train_pred, 'b+', label='Train_Huber')
plt.plot(y_test, y_test_pred, 'r+', label='Test_Huber')
plt.legend()
plt.show()

print('\n------------------ Red Neuronal sin capa oculta ---------------------------')

regr = MLPRegressor( hidden_layer_sizes=(), solver = 'lbfgs', alpha = 0.0, verbose = False, max_iter=20000)

regr.fit(X_train, y_train)
y_train_pred = regr.predict(X_train)
y_test_pred = regr.predict(X_test)
ToResults("MLPRegressor_0000", y_train, y_train_pred, y_test, y_test_pred)

print('\n------------------ Red Neuronal con 1 capa oculta ---------------------------')

regr = MLPRegressor( hidden_layer_sizes=(50,), solver = 'lbfgs', alpha = 0.1, verbose = False, max_iter=20000)

regr.fit(X_train, y_train)
y_train_pred = regr.predict(X_train)
y_test_pred = regr.predict(X_test)
ToResults("MLPRegressor_0050", y_train, y_train_pred, y_test, y_test_pred)



#%%
print('\n------------------------- Pruebas con Keras -----------------------------------------')
print('...........Pfff, hay que acertar con los learning rates y el optimizador............ ')
print('------------------ Red Neuronal Keras sin capa oculta, L2 ---------------------------')

try:
    import keras_core as keras
    import os
    os.environ["KERAS_BACKEND"] = "tensorflow"
    print("Usando Keras_Core")
except ModuleNotFoundError:
    import tensorflow.keras as keras
    print("Usando Tensorflow.Keras")

import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
tf.config.list_physical_devices('GPU')

nn = keras.Sequential()
nn.add(keras.layers.Dense(1, activation='linear'))

nn.compile(
    loss=keras.losses.MeanSquaredError(),
    optimizer=keras.optimizers.Adam(learning_rate=1e3),
#    optimizer=keras.optimizers.SGD(),
    metrics=['mean_absolute_error']
)
history = nn.fit(X_train, y_train, epochs=100, verbose=0)
ToResults("Keras_NN_0000_MSE", y_train, nn(X_train), y_test, nn(X_test))

print('------------------ Red Neuronal Keras 1 capa oculta, L2 ---------------------------')
nn = keras.Sequential()
nn.add(keras.layers.Dense(1000, activation='relu', kernel_initializer='he_uniform'))
nn.add(keras.layers.Dense(1, activation='linear'))

nn.compile(
    loss=keras.losses.MeanSquaredError(),
    optimizer = keras.optimizers.Adam(learning_rate=1.0),
#    optimizer=keras.optimizers.SGD(1e-1),
    metrics = ['mean_absolute_error']
)
history = nn.fit(X_train, y_train, epochs=200, verbose=0)

ToResults("Keras_NN_1000_MSE", y_train, nn(X_train), y_test, nn(X_test))


print('\n------------------ Red Neuronal Keras sin capa oculta, Huber ---------------------------')

nn = keras.Sequential()
nn.add(keras.layers.Dense(1, activation='linear'))

nn.compile(
    loss = keras.losses.Huber(delta=4e4),
    optimizer = keras.optimizers.Adam(learning_rate=1e3),
#    optimizer=keras.optimizers.SGD(1e-1),
    metrics = ['mean_absolute_error']
)
history = nn.fit(X_train, y_train, epochs=100, verbose=0)

ToResults("Keras_NN_0000_Huber", y_train, nn(X_train), y_test, nn(X_test))

print('\n------------------ Red Neuronal Keras 1 capa oculta, Huber ---------------------------')

nn = keras.Sequential()
nn.add(keras.layers.Dense(1000, activation='relu', kernel_initializer='he_uniform'))
nn.add(keras.layers.Dense(1, activation='linear'))

nn.compile(
    loss = keras.losses.Huber(delta=4e4),
    optimizer = keras.optimizers.Adam(learning_rate=1.0),
#    optimizer=keras.optimizers.SGD(1e-6),
    metrics = ['mean_absolute_error']
)
history = nn.fit(X_train, y_train, epochs=200, verbose=0)

ToResults("Keras_NN_1000_Huber", y_train, nn(X_train), y_test, nn(X_test))

#%%
print('\n--------------------- Resumen de Resultados ------------------------------')
print(results)

