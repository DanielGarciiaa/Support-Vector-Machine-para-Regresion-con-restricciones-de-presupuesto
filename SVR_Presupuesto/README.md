# SVR con restricción de presupuesto

Modelo de regresión que elige qué variables usar sin pasarse de un presupuesto. Ajusta un SVR lineal y selecciona las variables en un único problema de optimización, resuelto con [Gurobi](https://www.gurobi.com/).

Lo propuse en mi Trabajo de Fin de Grado, *Problemas de regresión con selección de características* (Grado en Matemáticas, Universidad de Cádiz, 2026).

## El modelo

```math
\begin{aligned}
\min_{w,b,\xi,\xi^*,v}\quad & \tfrac12\lVert w\rVert^2 + C\sum_{i=1}^{n}(\xi_i+\xi_i^*) \\
\text{s.a.}\quad & y_i-(w^\top x_i+b)\le \varepsilon+\xi_i, && i=1,\dots,n\\
& (w^\top x_i+b)-y_i\le \varepsilon+\xi_i^*, && i=1,\dots,n\\
& -Mv_j\le w_j\le Mv_j, && j=1,\dots,d\\
& \textstyle\sum_{j} c_jv_j\le B\\
& \xi_i,\xi_i^*\ge 0,\quad v_j\in\{0,1\}
\end{aligned}
```

Cada variable $j$ tiene un coste $c_j$ y $v_j$ indica si se usa. Si todos los costes son 1, $B$ es el número máximo de variables.

## Cómo probarlo

```bash
pip install -r requirements.txt
jupyter notebook ejemplo_sintetico.ipynb
```

El cuaderno usa datos inventados en los que solo importan 5 de 20 variables. Con $B = 5$, el modelo encuentra exactamente esas 5 y obtiene mejor R² en test (0,954) que usándolas todas (0,931).

Al final se compara con el SVR lineal clásico en dos casos, con los hiperparámetros elegidos por validación cruzada: uno con pocas variables útiles, donde gana el modelo con presupuesto, y otro en el que todas aportan, donde gana el clásico. El cuaderno se ejecuta en menos de un minuto.

Para usarlo con tus datos:

```python
from svr_presupuesto import svr_presupuesto, predecir_svr_presupuesto

w, v, b, xi, xi_star = svr_presupuesto(
    C=1.0, epsilon=0.1, B=5, X=X_train, y=y_train, Numero_obs=len(y_train))
y_pred = predecir_svr_presupuesto(X_test, w, b)
```

Escala antes las variables: la penalización de los pesos depende de sus unidades.

## Los experimentos de la memoria

`analisis_computacional.ipynb` compara la regresión lineal, el SVR, el filtro VIF, RFE y el modelo con presupuesto en la predicción de la temperatura crítica de superconductores ([datos de UCI](https://archive.ics.uci.edu/dataset/464/superconductivty+data)). Conserva las salidas de la ejecución con la que escribí la memoria, así que se puede leer en GitHub sin ejecutarlo.

| Variables | RFE | SVR con presupuesto |
|---|---|---|
| 10 | 0,626 | **0,659** |
| 20 | 0,664 | **0,714** |
| 30 | **0,711** | 0,700 |

*R² en test. Con las 81 variables, la regresión lineal obtiene 0,703 y el SVR, 0,692. Hay un solo reparto con 200 filas de test, así que las diferencias pequeñas no son concluyentes.*

El modelo con presupuesto necesitó unas 12 horas de cálculo en total; los demás, segundos. Las funciones del cuaderno están en `experimentos.py`.

## Licencia de Gurobi

`gurobipy` incluye una licencia limitada que basta para `ejemplo_sintetico.ipynb`. Admite unas 200 variables de optimización, y este modelo usa `2 × observaciones + 2 × variables + 1`. Para repetir la parte con presupuesto de los experimentos hace falta otra licencia; Gurobi ofrece [licencias académicas gratuitas](https://www.gurobi.com/academia/academic-program-and-licenses/).

## Licencia

[MIT](LICENSE)
