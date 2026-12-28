"""
SVR lineal con restricción de presupuesto (Sección 3.3 del TFG).

Implementación con Gurobi del problema de programación cuadrática entera mixta
(MIQP) descrito en la memoria.

Cambios respecto a la primera versión
-------------------------------------
1. Se ha eliminado la escritura incondicional de 'modelo_presupuesto.lp'. Ahora
   es opcional (`lp_file`), porque al integrar el modelo en una búsqueda en
   rejilla se resuelven decenas de instancias y escribir el fichero en cada una
   supone un coste de E/S puro que no aporta nada.
2. Se han añadido los parámetros `time_limit`, `mip_gap`, `threads` y `verbose`,
   imprescindibles para acotar el tiempo de una búsqueda en rejilla y para
   documentar la calidad de la solución obtenida.
3. Se ha añadido una cota Big-M AJUSTADA (`calcular_M_ajustada`), que es la que
   describe la memoria: mucho más pequeña que la trivial y, por tanto, con una
   relajación lineal mucho más apretada y una resolución más rápida.
4. Se han eliminado las restricciones redundantes xi_i >= 0 y xi*_i >= 0, que ya
   quedaban impuestas por la cota inferior de las variables. Esto reduce a la
   mitad el número de restricciones del modelo.
5. Las restricciones se construyen con la API matricial de Gurobi en lugar de
   con bucles de Python, lo que acelera notablemente la construcción del modelo.
6. Se comprueba el estado de la optimización antes de leer la solución, de modo
   que un límite de tiempo alcanzado o un modelo inviable produzcan un error
   informativo en lugar de una excepción opaca de gurobipy.
"""

import numpy as np
import gurobipy as gp
from gurobipy import GRB


# =====================================================================
#  Cotas Big-M
# =====================================================================

def calcular_M(C, epsilon, y):
    """
    Cota superior TRIVIAL para |w_j|, derivada de la función objetivo.

    La solución (w=0, v=0, b=mediana(y)) es siempre factible, para cualquier
    presupuesto B >= 0. Su valor objetivo

        Obj_trivial = C * sum_i (xi_i + xi_i*)

    es por tanto una cota superior del óptimo. Como en el óptimo se cumple
    (1/2)||w||^2 <= Obj_optimo <= Obj_trivial, se obtiene

        |w_j| <= ||w||_2 <= sqrt(2 * Obj_trivial).

    Es una cota SIEMPRE VÁLIDA pero muy floja: no usa ninguna información sobre
    la estructura del problema. Se conserva como respaldo y como referencia con
    la que comparar la cota ajustada.
    """
    y_np = np.asarray(y, dtype=float).ravel()
    b0 = np.median(y_np)
    xi = np.maximum(0.0, y_np - b0 - epsilon)
    xi_star = np.maximum(0.0, b0 - y_np - epsilon)
    obj_trivial = C * np.sum(xi + xi_star)

    if obj_trivial <= 0:
        # Caso degenerado: con w=0 todas las observaciones caen ya dentro del
        # tubo epsilon-insensible. Cualquier M > 0 es válido.
        return 1.0

    return float(np.sqrt(2.0 * obj_trivial))


def _resolver_svr_continuo(C, epsilon, X, y, indices=None, verbose=False):
    """
    Resuelve el SVR lineal SIN restricción de presupuesto, opcionalmente
    restringido al subconjunto de características `indices`.

    Es un problema cuadrático continuo (sin variables binarias), de resolución
    muy rápida. Devuelve (w, b, valor_objetivo), con w de longitud completa y
    ceros fuera de `indices`.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, d = X.shape

    if indices is None:
        indices = np.arange(d)
    indices = np.asarray(indices, dtype=int)
    X_sub = X[:, indices]
    d_sub = X_sub.shape[1]

    modelo = gp.Model("SVR_continuo")
    modelo.setParam("OutputFlag", 1 if verbose else 0)

    w = modelo.addMVar(d_sub, lb=-GRB.INFINITY, name="w")
    b = modelo.addVar(lb=-GRB.INFINITY, name="b")
    xi = modelo.addMVar(n, lb=0.0, name="xi")
    xi_star = modelo.addMVar(n, lb=0.0, name="xi_star")

    modelo.setObjective(0.5 * (w @ w) + C * (xi.sum() + xi_star.sum()),
                        GRB.MINIMIZE)

    pred = X_sub @ w + b
    modelo.addConstr(y - pred <= epsilon + xi, name="c1")
    modelo.addConstr(pred - y <= epsilon + xi_star, name="c2")

    modelo.optimize()

    if modelo.SolCount == 0:
        return None, None, None

    w_full = np.zeros(d)
    w_full[indices] = w.X
    return w_full, float(b.X), float(modelo.ObjVal)


def calcular_M_ajustada(C, epsilon, B, X, y, costes=None, verbose=False):
    """
    Cota superior AJUSTADA para |w_j|, siguiendo el procedimiento descrito en la
    memoria (Sección 3.3).

    Procedimiento
    -------------
    1. Se resuelve el SVR SIN restricción de presupuesto, obteniendo w_full.
    2. Se seleccionan, de forma voraz por |w_full_j| decreciente, tantas
       características como permita el presupuesto B.
    3. Se vuelve a resolver el SVR restringido a ese subconjunto. Su valor
       objetivo UB es una cota superior VÁLIDA del óptimo del MIQP, porque esa
       solución es factible para el problema completo (basta tomar v_j = 1 en
       las características elegidas, cuyo coste no excede B).
    4. De (1/2)||w*||^2 <= Obj* <= UB se obtiene M = sqrt(2 * UB).

    Esta cota es mucho menor que la trivial porque parte de una solución de
    buena calidad en lugar de la solución nula, lo que aprieta la relajación
    lineal del Big-M y acelera considerablemente la resolución del MIQP.

    Si algún paso falla, se devuelve la cota trivial, que siempre es válida.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    d = X.shape[1]

    costes = np.ones(d) if costes is None else np.asarray(costes, dtype=float)

    w_full, _, _ = _resolver_svr_continuo(C, epsilon, X, y, verbose=verbose)
    if w_full is None:
        return calcular_M(C, epsilon, y)

    # Selección voraz respetando el presupuesto sum_j c_j v_j <= B
    orden = np.argsort(-np.abs(w_full))
    seleccion, gastado = [], 0.0
    for j in orden:
        if gastado + costes[j] <= B:
            seleccion.append(j)
            gastado += costes[j]

    if not seleccion:
        # Ninguna característica cabe en el presupuesto: el óptimo es w = 0.
        return 1.0

    _, _, ub = _resolver_svr_continuo(C, epsilon, X, y,
                                      indices=seleccion, verbose=verbose)
    if ub is None or ub <= 0:
        return calcular_M(C, epsilon, y)

    return float(np.sqrt(2.0 * ub))


# =====================================================================
#  Modelo principal (MIQP)
# =====================================================================

def svr_presupuesto(C, epsilon, B, X, y, Numero_obs, costes=None, M=None,
                    metodo_M="ajustada", time_limit=None, mip_gap=None,
                    threads=None, verbose=False, lp_file=None,
                    devolver_info=False):
    """
    SVR lineal con restricción de presupuesto (Sección 3.3 del TFG).

    Parámetros
    ----------
    C : float
        Parámetro de regularización (penalización de las holguras).
    epsilon : float
        Anchura del tubo epsilon-insensible.
    B : float
        Presupuesto máximo para el coste total de las variables activas.
    X, y : array-like
        Datos de entrenamiento.
    Numero_obs : int
        Número de observaciones de entrenamiento.
    costes : array-like, opcional
        Coste c_j de cada característica. Por defecto c_j = 1, de modo que B
        actúa como número máximo de variables activas.
    M : float, opcional
        Constante Big-M de la restricción de enlace. Si es None se calcula
        automáticamente según `metodo_M`.
    metodo_M : {"ajustada", "trivial"}
        Método de cálculo de la cota Big-M cuando M is None. "ajustada" (por
        defecto) usa `calcular_M_ajustada`, que exige resolver dos problemas
        cuadráticos continuos adicionales, muy baratos frente al MIQP, y produce
        una cota bastante menor. "trivial" usa `calcular_M`.
    time_limit : float, opcional
        Límite de tiempo en segundos. Al alcanzarlo, Gurobi devuelve la mejor
        solución encontrada hasta ese momento, que puede no ser óptima; el gap
        de optimalidad queda registrado en `info`. Sin límite, una instancia
        difícil puede bloquear la ejecución indefinidamente.
    mip_gap : float, opcional
        Gap relativo de optimalidad con el que darse por satisfecho (p. ej. 0.01
        para un 1 %). Acelera mucho la resolución a cambio de no garantizar el
        óptimo exacto.
    threads : int, opcional
        Número de hilos de Gurobi. Conviene fijarlo a 1 si se paraleliza por
        fuera (n_jobs > 1 en GridSearchCV), para no sobresuscribir la CPU.
    verbose : bool
        Muestra el log de Gurobi.
    lp_file : str, opcional
        Si se indica, escribe el modelo en ese fichero .lp. Por defecto no se
        escribe nada.
    devolver_info : bool
        Si es True, añade un sexto elemento al valor devuelto con información
        sobre la resolución (estado, gap, tiempo, cota, M empleada).

    Devuelve
    --------
    (w_sol, v_sol, b_sol, xi_sol, xi_star_sol)  y, si devolver_info=True,
    un sexto elemento `info` (dict).
    """
    X_np = np.asarray(X, dtype=float)
    y_np = np.asarray(y, dtype=float).ravel()
    n_caracteristicas = X_np.shape[1]

    costes_np = (np.ones(n_caracteristicas) if costes is None
                 else np.asarray(costes, dtype=float))

    # ---------------------------------------------------------
    #                  COTA BIG-M
    # ---------------------------------------------------------
    if M is None:
        if metodo_M == "ajustada":
            M = calcular_M_ajustada(C, epsilon, B, X_np, y_np, costes_np)
        elif metodo_M == "trivial":
            M = calcular_M(C, epsilon, y_np)
        else:
            raise ValueError("metodo_M debe ser 'ajustada' o 'trivial'")

    modelo = gp.Model("SVR_presupuesto")
    modelo.setParam("OutputFlag", 1 if verbose else 0)
    if time_limit is not None:
        modelo.setParam("TimeLimit", float(time_limit))
    if mip_gap is not None:
        modelo.setParam("MIPGap", float(mip_gap))
    if threads is not None:
        modelo.setParam("Threads", int(threads))

    # ---------------------------------------------------------
    #                  VARIABLES
    # ---------------------------------------------------------
    # Las cotas de w se fijan directamente en +-M: es redundante con la
    # restricción de enlace, pero ayuda al preprocesado de Gurobi.
    w = modelo.addMVar(n_caracteristicas, lb=-M, ub=M, name="w")
    v = modelo.addMVar(n_caracteristicas, vtype=GRB.BINARY, name="v")
    b = modelo.addVar(lb=-GRB.INFINITY, name="b")
    # lb=0 ya impone la no negatividad: no hacen falta restricciones explícitas.
    xi = modelo.addMVar(Numero_obs, lb=0.0, name="xi")
    xi_star = modelo.addMVar(Numero_obs, lb=0.0, name="xi_star")

    # ---------------------------------------------------------
    #                  FUNCIÓN OBJETIVO
    # ---------------------------------------------------------
    modelo.setObjective(0.5 * (w @ w) + C * (xi.sum() + xi_star.sum()),
                        GRB.MINIMIZE)

    # ---------------------------------------------------------
    #                  RESTRICCIONES
    # ---------------------------------------------------------
    # Tubo epsilon-insensible
    pred = X_np @ w + b
    modelo.addConstr(y_np - pred <= epsilon + xi, name="tubo_sup")
    modelo.addConstr(pred - y_np <= epsilon + xi_star, name="tubo_inf")

    # Enlace Big-M entre w_j y v_j
    modelo.addConstr(w <= M * v, name="bigM_sup")
    modelo.addConstr(w >= -M * v, name="bigM_inf")

    # Presupuesto
    modelo.addConstr(costes_np @ v <= B, name="presupuesto")

    if lp_file is not None:
        modelo.update()
        modelo.write(lp_file)

    modelo.optimize()

    # ---------------------------------------------------------
    #                  EXTRAER SOLUCIÓN
    # ---------------------------------------------------------
    if modelo.SolCount == 0:
        raise RuntimeError(
            f"Gurobi terminó sin ninguna solución factible (status "
            f"{modelo.Status}). Si se ha fijado time_limit, probablemente sea "
            f"demasiado bajo para esta instancia; si no, revisa que B >= "
            f"min(costes) y que los datos no contengan valores no finitos."
        )

    w_sol = [float(val) for val in w.X]
    v_sol = [int(round(val)) for val in v.X]
    b_sol = float(b.X)
    xi_sol = [float(val) for val in xi.X]
    xi_star_sol = [float(val) for val in xi_star.X]

    if not devolver_info:
        return w_sol, v_sol, b_sol, xi_sol, xi_star_sol

    info = {
        "status": int(modelo.Status),
        "optimo": modelo.Status == GRB.OPTIMAL,
        "limite_tiempo_alcanzado": modelo.Status == GRB.TIME_LIMIT,
        "objetivo": float(modelo.ObjVal),
        "cota_inferior": float(modelo.ObjBound),
        "gap": float(modelo.MIPGap),
        "tiempo_s": float(modelo.Runtime),
        "M": float(M),
        "n_variables_activas": int(sum(v_sol)),
    }
    return w_sol, v_sol, b_sol, xi_sol, xi_star_sol, info


def predecir_svr_presupuesto(X_test, w_sol, b_sol):
    """
    Predicciones f(x) = <w, x> + b usando los pesos del SVR con restricción de
    presupuesto.
    """
    X_np = np.asarray(X_test, dtype=float)
    w = np.asarray(w_sol, dtype=float)
    return X_np.dot(w) + b_sol