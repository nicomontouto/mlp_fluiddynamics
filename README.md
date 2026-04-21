# Redes Neuronales Informadas por Física para Dinámica de Fluidos

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)

## Descripción

Implementación de Redes Neuronales Informadas por Física (PINNs, por sus siglas en inglés) aplicadas a dos problemas de dinámica de fluidos: (1) integración de trayectoria en un flujo de vórtice 2D, y (2) estimación de parámetros de un vórtice de Burgers a partir de datos experimentales de seguimiento de partículas. El proyecto demuestra cómo las restricciones físicas, codificadas mediante diferenciación automática (autograd), pueden incorporarse directamente a la función de pérdida de una red neuronal, habilitando tanto la simulación directa como la resolución de problemas inversos.

## Motivación

Los modelos puramente basados en datos tratan la física subyacente como una caja negra y requieren grandes conjuntos de datos etiquetados para generalizar bien. Las PINNs restringen la red para que satisfaga las ecuaciones gobernantes conocidas en un conjunto de puntos de colocación, reduciendo drásticamente la cantidad de datos de entrenamiento necesarios y produciendo soluciones físicamente consistentes. Esto las hace especialmente atractivas en computación científica e ingeniería, donde los datos son escasos pero las ecuaciones son conocidas — un escenario habitual en dinámica de fluidos computacional, finanzas cuantitativas y otras disciplinas.

## Metodología

### Parte 1: Problema Directo — Integración de Trayectoria

La red aprende a mapear el tiempo $t \mapsto \mathbf{X}(t) = (x(t), y(t))$ para una partícula arrastrada por un flujo de fuente-vórtice 2D. La pérdida total es:

$$
\mathcal{L} = \mathcal{L}_{\text{datos}} + \lambda\,\mathcal{L}_{\text{física}}
$$

donde $\mathcal{L}_{\text{datos}}$ penaliza las desviaciones respecto a $N_d$ puntos de trayectoria de referencia (calculados con RK4) y $\mathcal{L}_{\text{física}}$ impone la ODE $\dot{\mathbf{X}} = \mathbf{u}(\mathbf{X}, t)$ en $N_f$ puntos de colocación mediante autograd.

Un detalle clave de implementación es calcular las derivadas temporales **por componente**:

```python
dX_dt = torch.autograd.grad(
    Xhf[:, 0:1], t_ph,
    grad_outputs=torch.ones_like(Xhf[:, 0:1]),
    create_graph=True, retain_graph=True
)[0]
dY_dt = torch.autograd.grad(
    Xhf[:, 1:2], t_ph,
    grad_outputs=torch.ones_like(Xhf[:, 1:2]),
    create_graph=True
)[0]
dXdt = torch.cat([dX_dt, dY_dt], dim=1)
```

Esto calcula correctamente $\partial x / \partial t$ y $\partial y / \partial t$ de forma independiente, evitando el gradiente mezclado matemáticamente incorrecto que surge al diferenciar el vector de salida completo de una vez.

Se realizó un estudio de ablación sistemático sobre:
- Número de puntos de datos $N_d \in [2, 20]$
- Número de puntos de colocación físicos $N_f \in [5, 50]$
- Peso de la física $\lambda \in [10^{-6}, 10^{-1}]$ (espaciado logarítmico)
- Nueve arquitecturas de red (1–3 capas ocultas, 16–64 neuronas por capa)

### Parte 2: Problema Inverso — Estimación de Parámetros del Vórtice de Burgers

Una PINN con **parámetros físicos entrenables** $(\alpha, \Gamma, r_0)$ se entrena sobre datos experimentales dispersos de seguimiento de partículas en un vórtice de Burgers:

$$
u_x = -\alpha x - \frac{\Gamma}{2\pi}\frac{y}{r^2}\!\left[1 - e^{-r^2/r_0^2}\right], \qquad
u_y = -\alpha y + \frac{\Gamma}{2\pi}\frac{x}{r^2}\!\left[1 - e^{-r^2/r_0^2}\right]
$$

Los parámetros físicos se declaran como objetos `torch.nn.Parameter` y se optimizan conjuntamente con los pesos de la red mediante Adam. El tiempo se normaliza a $[0, 1]$ para un mejor condicionamiento de la red, y se aplica un scheduler de tasa de aprendizaje escalonado. El resultado es la reconstrucción simultánea de la trayectoria de la partícula y la identificación de los tres parámetros del vórtice a partir únicamente de los datos de trayectoria.

## Estructura del Proyecto

```
mlp_fluiddynamics/
├── notebooks/
│   └── mlp_fluiddynamics.ipynb   # Notebook principal (Partes 1 y 2)
├── data/                          # Placeholder para archivos de datos locales
├── requirements.txt
└── README.md
```

Los datos experimentales de seguimiento de partículas (`posiciones.txt`) se descargan automáticamente desde Google Drive al ejecutar la Parte 2 del notebook.

## Resultados

**Parte 1 — Integración de Trayectoria**
- La PINN reconstruye con precisión la trayectoria del vórtice dentro de la ventana de entrenamiento $[0, T]$ con tan solo 10 puntos de datos y 20 puntos de colocación.
- Imponer la restricción física sobre $[0, 2T]$ extiende la región de validez pero no elimina el error de extrapolación más allá de la ventana de datos.
- Arquitectura óptima: 2 capas ocultas × 32 neuronas (mejor balance precisión/costo computacional). El ancho de capas contribuye más que la profundidad.
- Valores pequeños de $\lambda$ ($10^{-4}$–$10^{-5}$) producen el mejor equilibrio entre fidelidad a los datos y consistencia física.

**Parte 2 — Estimación de Parámetros**
- La PINN converge a estimaciones físicamente consistentes de $\alpha$, $\Gamma$ y $r_0$ a partir de datos de seguimiento dispersos (~20 fotogramas).
- La trayectoria reconstruida exhibe la estructura espiral característica del flujo de vórtice de Burgers.
- La regularización física ($\lambda = 5 \times 10^{-3}$) es esencial: sin ella, la red sobreajusta el ruido y produce soluciones no físicas.

## Uso

```bash
pip install -r requirements.txt
jupyter notebook notebooks/mlp_fluiddynamics.ipynb
```

Ejecutar las celdas en orden. La Parte 1 usa únicamente cómputo local (la solución de referencia RK4 se genera al vuelo). La Parte 2 requiere conexión a internet para descargar `posiciones.txt` en la primera ejecución.

**Hardware:** Todos los experimentos corren en CPU. La aceleración por GPU (CUDA) se activa automáticamente si está disponible.

## Stack Tecnológico

| Herramienta | Rol |
|-------------|-----|
| Python 3.10+ | Lenguaje principal |
| PyTorch | Red neuronal y diferenciación automática (autograd) |
| NumPy | Cómputo numérico |
| matplotlib | Visualización de trayectorias y resultados |
| tqdm | Barras de progreso durante el entrenamiento |
| gdown | Descarga automática de datos experimentales desde Google Drive |

## Trabajo Futuro

- Muestreo adaptativo de puntos de colocación (e.g., refinamiento basado en residuo) para concentrar los puntos físicos donde el residuo de la ODE es mayor.
- Extensión al vórtice de Burgers 3D incluyendo la componente axial.
- Cuantificación de incertidumbre mediante PINNs bayesianas o métodos de ensamble.
- Comparación contra solvers de diferencias finitas y espectrales para las mismas configuraciones de flujo.
- Transfer learning: pre-entrenar con datos sintéticos y ajustar con mediciones experimentales.
