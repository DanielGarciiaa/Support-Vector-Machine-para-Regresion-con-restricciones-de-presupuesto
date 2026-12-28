"""
Funciones del cuaderno `analisis_computacional.ipynb` (Capítulo 4 de la memoria).

- Datos: `cargar_datos`, `reducir_muestra`, `escalar`.
- Filtro VIF: `calcular_vif`, `filtro_vif`.
- Modelos: la clase `Experimento` ajusta cada método y guarda sus métricas,
  pesos y tiempos, con los que se construyen las tablas finales.

El conjunto de test solo se usa para calcular las métricas de cada modelo ya
ajustado. La selección de variables y de hiperparámetros usa solo el entrenamiento.
"""

import io
import json
import os
import time
import zipfile
from contextlib import contextmanager
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR, LinearSVR

RANDOM_STATE = 42
N_FOLDS = 3
REJILLA_C = [1, 10, 100]
REJILLA_EPSILON = [0.001, 0.01, 0.1]

# Un peso se considera nulo por debajo de esta tolerancia: los resolutores
# devuelven los ceros como valores del orden de 1e-12.
TOL_ACTIVA = 1e-8

URL_DATOS = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"


# =====================================================================
#  Datos
# =====================================================================

def cargar_datos(ruta):
    """Lee el CSV de UCI y, si no está en `ruta`, lo descarga antes."""
    if not os.path.exists(ruta):
        with urlopen(URL_DATOS, timeout=120) as respuesta:
            contenido = respuesta.read()
        with zipfile.ZipFile(io.BytesIO(contenido)) as z, open(ruta, "wb") as f:
            f.write(z.read("train.csv"))
    return pd.read_csv(ruta)


def reducir_muestra(df, n, random_state=RANDOM_STATE):
    """Muestra aleatoria simple de `n` filas, en el orden del fichero original."""
    return df.sample(n=n, random_state=random_state).sort_index().reset_index(drop=True)


def escalar(X_train, X_test, y_train, y_test):
    """
    Escala X e y a [0, 1] con el mínimo y el máximo del entrenamiento.
    Devuelve los cuatro conjuntos escalados y el escalador de y.
    """
    escalador_X = MinMaxScaler().fit(X_train)
    escalador_y = MinMaxScaler().fit(y_train.reshape(-1, 1))
    tabla = lambda X: pd.DataFrame(escalador_X.transform(X), columns=X.columns, index=X.index)
    vector = lambda y: escalador_y.transform(y.reshape(-1, 1)).ravel()
    return tabla(X_train), tabla(X_test), vector(y_train), vector(y_test), escalador_y


# =====================================================================
#  Filtro VIF (Sección 3.1.2)
# =====================================================================

def calcular_vif(X):
    """VIF_j = 1 / (1 - R2_j), con R2_j de la regresión de z_j sobre el resto."""
    Z = X.to_numpy(dtype=float)
    vifs = []
    for j in range(Z.shape[1]):
        otras = np.delete(Z, j, axis=1)
        r2 = LinearRegression().fit(otras, Z[:, j]).score(otras, Z[:, j])
        vifs.append(1.0 / (1.0 - min(r2, 1 - 1e-10)))   # evita dividir por cero
    return pd.Series(vifs, index=X.columns, name="VIF").sort_values(ascending=False)


def filtro_vif(X, umbral=5.0):
    """Elimina de una en una la variable con mayor VIF hasta que ninguna supera el umbral."""
    restantes = list(X.columns)
    while len(restantes) > 1:
        vif = calcular_vif(X[restantes])
        if vif.iloc[0] <= umbral:
            break
        print(f"Eliminando '{vif.index[0]}' (VIF = {vif.iloc[0]:.2f} > {umbral})")
        restantes.remove(vif.index[0])
    return restantes


# =====================================================================
#  RFE (Sección 3.2)
# =====================================================================

def camino_rfe(X, y, C, epsilon, objetivos, paso=5):
    """
    Elimina las variables con menor w_j^2, de `paso` en `paso`, hasta el menor de
    los tamaños `objetivos`. Devuelve {tamaño: variables}. El paso se recorta
    cuando hace falta para pasar exactamente por cada tamaño objetivo.

    El orden se calcula con LinearSVR y pérdida cuadrática (ecuación 4.1), mucho
    más rápido que el SVR del Capítulo 2. Solo sirve para ordenar las variables:
    el modelo que se valida y se presenta es siempre el SVR del Capítulo 2.
    """
    objetivos = sorted(objetivos, reverse=True)
    activas = list(X.columns)
    camino = {len(activas): list(activas)}
    while len(activas) > objetivos[-1]:
        ranking = Pipeline([
            ("scaler", MinMaxScaler()),
            ("svr", LinearSVR(C=C, epsilon=epsilon, loss="squared_epsilon_insensitive",
                              dual=False, tol=1e-4, max_iter=20000,
                              intercept_scaling=10.0, random_state=RANDOM_STATE)),
        ]).fit(X[activas], y)
        importancia = ranking["svr"].coef_.ravel() ** 2
        siguiente = max(t for t in objetivos if t < len(activas))
        n_eliminar = min(paso, len(activas) - siguiente)
        for variable in [activas[i] for i in np.argsort(importancia)[:n_eliminar]]:
            activas.remove(variable)
        camino[len(activas)] = list(activas)
    return camino


def crear_svr(C=1.0, epsilon=0.1):
    """SVR lineal del Capítulo 2, con el escalado dentro del Pipeline."""
    return Pipeline([("scaler", MinMaxScaler()),
                     ("svr", SVR(kernel="linear", C=C, epsilon=epsilon))])


# =====================================================================
#  SVR con restricción de presupuesto (Sección 3.3)
# =====================================================================

class SVRPresupuesto(BaseEstimator, RegressorMixin):
    """
    Modelo de `svr_presupuesto.py` con la interfaz de scikit-learn, para poder
    validarlo con GridSearchCV igual que el resto. El coste de cada variable es 1.
    """

    def __init__(self, B=10, C=1.0, epsilon=0.1, time_limit=None, mip_gap=None):
        self.B = B
        self.C = C
        self.epsilon = epsilon
        self.time_limit = time_limit
        self.mip_gap = mip_gap

    def fit(self, X, y):
        from svr_presupuesto import svr_presupuesto   # solo aquí hace falta Gurobi
        w, v, b, _, _, self.info_ = svr_presupuesto(
            C=self.C, epsilon=self.epsilon, B=self.B, X=X, y=y, Numero_obs=len(y),
            time_limit=self.time_limit, mip_gap=self.mip_gap, devolver_info=True)
        self.coef_, self.v_, self.intercept_ = np.array(w), np.array(v), b
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


# =====================================================================
#  Experimento
# =====================================================================

def formatear_tiempo(segundos):
    if segundos < 60:
        return f"{segundos:.2f} s"
    minutos, resto = divmod(segundos, 60)
    return f"{int(minutos)} min {resto:.0f} s"


class Experimento:
    """
    Ajusta los modelos sobre una misma partición y guarda sus resultados.

    resultados : lista con las métricas de cada modelo, en unidades originales
    pesos      : {modelo: pesos w_j sobre todas las variables}, con 0 en las no usadas
    tiempos    : {proceso: segundos}
    """

    def __init__(self, X_train, y_train, X_test, y_test, escalador_y):
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.escalador_y = escalador_y
        self.resultados, self.pesos, self.tiempos = [], {}, {}

    # ------------------------------------------------------------ utilidades

    @contextmanager
    def _cronometro(self, nombre):
        inicio = time.perf_counter()
        yield
        self.tiempos[nombre] = time.perf_counter() - inicio

    def _particiones(self):
        return KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def _kelvin(self, y):
        return self.escalador_y.inverse_transform(np.reshape(y, (-1, 1))).ravel()

    def _guardar(self, nombre, metricas, pesos):
        """Añade un modelo o sustituye el que tenga el mismo nombre."""
        self.resultados = [r for r in self.resultados if r["modelo"] != nombre]
        self.resultados.append(metricas)
        self.pesos[nombre] = pesos

    def _evaluar(self, modelo, variables, nombre, **extra):
        """Calcula las métricas en kelvin, registra los pesos y guarda el resultado."""
        pesos = pd.Series(0.0, index=self.X_train.columns)
        pesos[variables] = modelo[-1].coef_.ravel()
        metricas = {"modelo": nombre, "n_activas": int((pesos.abs() > TOL_ACTIVA).sum())}
        real = {"train": self._kelvin(self.y_train), "test": self._kelvin(self.y_test)}
        prediccion = {"train": self._kelvin(modelo.predict(self.X_train[variables])),
                      "test": self._kelvin(modelo.predict(self.X_test[variables]))}
        for clave, medida in [("R2", r2_score), ("ECM", mean_squared_error),
                              ("MAE", mean_absolute_error)]:
            for parte in ("train", "test"):
                metricas[f"{clave}_{parte}"] = medida(real[parte], prediccion[parte])
        metricas.update(extra)
        self._guardar(nombre, metricas, pesos)
        return metricas

    # --------------------------------------------------------------- modelos

    def regresion_lineal(self, variables, nombre):
        """Regresión lineal múltiple por mínimos cuadrados (Sección 1.2)."""
        modelo = Pipeline([("scaler", MinMaxScaler()), ("lr", LinearRegression())])
        with self._cronometro(f"Ajuste — {nombre}"):
            modelo.fit(self.X_train[variables], self.y_train)
        self._evaluar(modelo, variables, nombre,
                      tiempo_s=self.tiempos[f"Ajuste — {nombre}"])

    def svr(self, variables, nombre):
        """SVR lineal con (C, epsilon) elegidos por validación cruzada."""
        rejilla = GridSearchCV(
            crear_svr(), {"svr__C": REJILLA_C, "svr__epsilon": REJILLA_EPSILON},
            scoring="r2", cv=self._particiones(), n_jobs=-1)
        with self._cronometro(f"GridSearchCV — {nombre}"):
            rejilla.fit(self.X_train[variables], self.y_train)
        C, epsilon = rejilla.best_params_["svr__C"], rejilla.best_params_["svr__epsilon"]
        segundos = self.tiempos[f"GridSearchCV — {nombre}"]
        print(f"[{nombre}] Mejores hiperparámetros (3-fold CV): "
              f"C = {C}, epsilon = {epsilon} (R2_cv = {rejilla.best_score_:.4f})")
        print(f"    Tiempo de la búsqueda: {formatear_tiempo(segundos)}")
        self._evaluar(rejilla.best_estimator_, variables, nombre,
                      tiempo_s=segundos, best_C=C, best_epsilon=epsilon)
        return rejilla

    def validar_rfe(self, tamanos):
        """
        Validación cruzada de (C, epsilon) para cada tamaño, con RFE ejecutado
        dentro de cada partición (esquema anidado de la Sección 3.2.2).
        """
        particiones = list(self._particiones().split(self.X_train))
        combinaciones = [(C, e) for C in REJILLA_C for e in REJILLA_EPSILON]
        print(f"Búsqueda en rejilla con RFE anidado para k in {tamanos}")
        print(f"{len(combinaciones)} combinaciones (C, epsilon) x {N_FOLDS} folds = "
              f"{len(combinaciones) * N_FOLDS} caminos de RFE. "
              "Esto puede tardar varios minutos.\n")
        filas, inicio = [], time.time()
        with self._cronometro("GridSearch RFE anidado (todos los k)"):
            for i, (C, epsilon) in enumerate(combinaciones, start=1):
                r2 = {k: [] for k in tamanos}
                for ajuste, validacion in particiones:
                    X_a, y_a = self.X_train.iloc[ajuste], self.y_train[ajuste]
                    X_v, y_v = self.X_train.iloc[validacion], self.y_train[validacion]
                    camino = camino_rfe(X_a, y_a, C, epsilon, tamanos)
                    for k in tamanos:
                        modelo = crear_svr(C, epsilon).fit(X_a[camino[k]], y_a)
                        r2[k].append(r2_score(y_v, modelo.predict(X_v[camino[k]])))
                filas += [{"k": k, "C": C, "epsilon": epsilon, "R2_cv_mean": np.mean(r2[k]),
                           "R2_cv_std": np.std(r2[k])} for k in tamanos]
                resumen = "  ".join(f"k={k}: {np.mean(r2[k]):.4f}" for k in tamanos)
                print(f"  [{i:2d}/{len(combinaciones)}] C = {C:<6} epsilon = {epsilon:<6} "
                      f"| {resumen}   ({time.time() - inicio:.0f}s)")
        print(f"\nTiempo total de la búsqueda: {time.time() - inicio:.0f}s")
        return pd.DataFrame(filas)

    def rfe(self, k, C, epsilon, r2_cv):
        """RFE sobre todo el entrenamiento y ajuste del SVR con las k variables."""
        nombre = f"SVR lineal (RFE, k={k})"
        with self._cronometro(f"RFE final (k={k})"):
            variables = camino_rfe(self.X_train, self.y_train, C, epsilon, [k])[k]
        modelo = crear_svr(C, epsilon)
        with self._cronometro(f"Ajuste — {nombre}"):
            modelo.fit(self.X_train[variables], self.y_train)
        t_rfe, t_ajuste = self.tiempos[f"RFE final (k={k})"], self.tiempos[f"Ajuste — {nombre}"]
        metricas = self._evaluar(modelo, variables, nombre, tiempo_s=t_rfe + t_ajuste,
                                 best_C=C, best_epsilon=epsilon)
        print(f"[{nombre}] C = {C}, epsilon = {epsilon} (R2_cv = {r2_cv:.4f}) "
              f"-> R2_test = {metricas['R2_test']:.4f}")
        print(f"    Tiempo: RFE {formatear_tiempo(t_rfe)} + ajuste {formatear_tiempo(t_ajuste)}")
        print(f"    Variables seleccionadas: {variables}\n")

    def presupuesto(self, B, limite_cv, limite_final, gap_cv=0.05, ruta=None):
        """
        SVR con presupuesto B: validación cruzada de (C, epsilon) y ajuste final.

        Los límites son segundos por problema. En la validación cruzada basta con
        un gap del 5 %, porque solo se comparan combinaciones entre sí. Con `ruta`,
        el resultado se guarda en un JSON que lee `restaurar_presupuestos`.
        """
        nombre = f"SVR presupuesto (B={B})"
        n_cv = len(REJILLA_C) * len(REJILLA_EPSILON) * N_FOLDS
        print(f"=== Presupuesto B = {B} ===")
        print(f"MIQP a resolver: {n_cv} de validación cruzada + 1 reajuste final.")
        print(f"Cota superior del tiempo: {formatear_tiempo(n_cv * limite_cv + limite_final)}\n")
        crear = lambda **p: Pipeline([("scaler", MinMaxScaler()),
                                      ("presupuesto", SVRPresupuesto(B=B, **p))])
        variables = list(self.X_train.columns)

        print(f"[{nombre}] Fase 1: {n_cv} MIQP de validación cruzada (<= {limite_cv}s cada uno)...")
        rejilla = GridSearchCV(
            crear(time_limit=limite_cv, mip_gap=gap_cv),
            {"presupuesto__C": REJILLA_C, "presupuesto__epsilon": REJILLA_EPSILON},
            scoring="r2", cv=self._particiones(), refit=False)
        with self._cronometro(f"GridSearchCV MIQP — {nombre}"):
            rejilla.fit(self.X_train, self.y_train)
        C = rejilla.best_params_["presupuesto__C"]
        epsilon = rejilla.best_params_["presupuesto__epsilon"]

        print(f"    Fase 2: reajuste final (<= {limite_final}s)...")
        modelo = crear(C=C, epsilon=epsilon, time_limit=limite_final)
        with self._cronometro(f"Reajuste final MIQP — {nombre}"):
            modelo.fit(self.X_train, self.y_train)

        info = modelo[-1].info_
        segundos = (self.tiempos[f"GridSearchCV MIQP — {nombre}"]
                    + self.tiempos[f"Reajuste final MIQP — {nombre}"])
        metricas = self._evaluar(modelo, variables, nombre, B=B, best_C=C, best_epsilon=epsilon,
                                 tiempo_s=segundos, gap=info["gap"], optimo=info["optimo"],
                                 M=info["M"])
        estado = "óptimo" if info["optimo"] else (
            "LÍMITE DE TIEMPO ALCANZADO" if info["limite_tiempo_alcanzado"]
            else f"detenido (status {info['status']})")
        activas = [z for z, w in self.pesos[nombre].items() if abs(w) > TOL_ACTIVA]
        print(f"    Mejores hiperparámetros (3-fold CV): C = {C}, epsilon = {epsilon} "
              f"(R2_cv = {rejilla.best_score_:.4f})")
        print(f"    v_j = 1: {modelo[-1].v_.sum()} variables | w_j != 0: {len(activas)} variables | "
              f"tiempo: {formatear_tiempo(segundos)}")
        print(f"    Reajuste final: {estado} | gap = {info['gap']:.2%} | "
              f"M = {info['M']:.4f} | Gurobi {info['tiempo_s']:.1f}s")
        if info["limite_tiempo_alcanzado"]:
            print("    [Aviso] La solución puede no ser óptima. Sube limite_final.")
        print(f"    Variables activas: {activas}\n")
        if ruta:
            self._guardar_en_disco(ruta, B, metricas, self.pesos[nombre])

    # ------------------------------------------------------ guardar y cargar

    @staticmethod
    def _leer(ruta):
        if not os.path.exists(ruta):
            return {}
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)

    def _guardar_en_disco(self, ruta, B, metricas, pesos):
        estado = self._leer(ruta)
        estado[str(B)] = {"metrics": metricas, "pesos": pesos.tolist(),
                          "feature_names": pesos.index.tolist()}
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(estado, f, ensure_ascii=False, indent=1,
                      default=lambda valor: valor.item())
        print(f"Resultado guardado en '{ruta}'.")

    def restaurar_presupuestos(self, ruta):
        """Carga los presupuestos ya resueltos, sin volver a resolver ningún MIQP."""
        estado = self._leer(ruta)
        for B in sorted(estado, key=int):
            metricas = estado[B]["metrics"]
            self._guardar(metricas["modelo"], metricas,
                          pd.Series(estado[B]["pesos"], index=estado[B]["feature_names"]))
        return [int(B) for B in sorted(estado, key=int)]

    # ---------------------------------------------------------------- tablas

    def tabla_comparativa(self):
        """Tabla 4.5 de la memoria, con el tiempo de cada modelo."""
        tabla = pd.DataFrame(self.resultados)[
            ["modelo", "n_activas", "R2_train", "R2_test", "ECM_train", "ECM_test",
             "MAE_train", "MAE_test", "tiempo_s"]]
        return tabla.assign(tiempo=tabla["tiempo_s"].map(formatear_tiempo)).round(4)

    def tabla_tiempos(self):
        """Tiempo de cada proceso ejecutado en esta sesión."""
        tabla = (pd.Series(self.tiempos, name="segundos").to_frame().rename_axis("proceso")
                 .sort_values("segundos", ascending=False))
        return tabla.assign(tiempo=tabla["segundos"].map(formatear_tiempo)).round(3)

    def variables_activas(self, nombres_cortos):
        """Tabla 4.7: 1 si la variable tiene peso no nulo en el modelo, 0 si no."""
        pesos = pd.DataFrame(self.pesos).reindex(self.X_train.columns)
        activas = (pesos.abs() > TOL_ACTIVA).astype(int).rename(columns=nombres_cortos)
        return activas.rename_axis("Variable")
