"""
Definición de los escenarios experimentales del proyecto.

Este archivo centraliza las características de los tableros
que utilizaremos para comparar A* y LLM.

Cada escenario define sus dimensiones, posición inicial,
objetivo, obstáculos y posibles cambios dinámicos.

Separar los escenarios de los agentes permite modificar
los experimentos sin alterar los algoritmos de navegación.
"""

from gridworld import GridWorld


# Diccionario que contiene todos los escenarios experimentales.
SCENARIOS = {

    # -------------------------------------------------
    # S1. NAVEGACIÓN BÁSICA
    # -------------------------------------------------

    "S1": {
        "name": "Basic navigation",
        "rows": 5,
        "cols": 5,
        "start": (0, 0),
        "goal": (4, 4),
        "obstacles": [],
        "obstacle_step": None,
        "new_obstacle": None
    },

    # -------------------------------------------------
    # S2. NAVEGACIÓN CON OBSTÁCULOS
    # -------------------------------------------------

    "S2": {
        "name": "Navigation with obstacles",
        "rows": 5,
        "cols": 5,
        "start": (0, 0),
        "goal": (4, 4),
        "obstacles": [
            (0, 2),
            (1, 2),
            (3, 1),
            (3, 2),
            (3, 3)
        ],
        "obstacle_step": None,
        "new_obstacle": None
    },

    # -------------------------------------------------
    # S3. DESVÍO OBLIGATORIO
    # -------------------------------------------------

    "S3": {
        "name": "Forced detour",
        "rows": 5,
        "cols": 5,
        "start": (0, 0),
        "goal": (0, 4),
        "obstacles": [
            (0, 2),
            (1, 2)
        ],
        "obstacle_step": None,
        "new_obstacle": None
    }
}


# -------------------------------------------------
# VARIANTES DINÁMICAS
# -------------------------------------------------

# Reutilizamos las características de los escenarios
# estáticos para garantizar que las condiciones iniciales
# sean exactamente las mismas.

SCENARIOS["D1"] = {
    **SCENARIOS["S2"],
    "name": "Dynamic navigation with obstacles",
    "obstacle_step": 3,
    "new_obstacle": (2, 2)
}

SCENARIOS["D2"] = {
    **SCENARIOS["S3"],
    "name": "Dynamic forced detour",
    "obstacle_step": 3,
    "new_obstacle": (2, 2)
}


def create_scenario(scenario_id):
    """
    Crea una nueva instancia del escenario solicitado.

    Parámetros:
        scenario_id: identificador del escenario,
                     por ejemplo S1, S2 o D1.

    Devuelve:
        Una nueva instancia del entorno GridWorld.

    Cada llamada crea un entorno independiente para
    evitar que una ejecución afecte a las siguientes.
    """

    # Recuperamos la configuración del escenario.
    config = SCENARIOS[scenario_id]

    # Construimos un nuevo entorno con esos parámetros.
    return GridWorld(
        rows=config["rows"],
        cols=config["cols"],
        start=config["start"],
        goal=config["goal"],
        obstacles=config["obstacles"]
    )