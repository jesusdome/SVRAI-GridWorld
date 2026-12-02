"""
Comparación experimental entre A* y LLM.

Este archivo permite ejecutar ambos agentes sobre
el mismo escenario GridWorld y comparar sus resultados.

Cada agente utiliza una instancia independiente del entorno,
pero ambos parten de las mismas condiciones iniciales.
"""

import time

from gridworld import GridWorld
from agents.astar_agent import AStarAgent
from agents.llm_agent import LLMAgent


def create_environment():
    """
    Crea el escenario utilizado para comparar los agentes.

    Cada llamada devuelve un entorno nuevo, evitando que
    la ejecución de un agente afecte al otro.
    """

    return GridWorld(
        rows=5,
        cols=5,
        start=(0, 0),
        goal=(4, 4),
        obstacles=[
            (0, 2),
            (1, 2),
            (3, 1),
            (3, 2),
            (3, 3)
        ]
    )


def run_astar():
    """
    Ejecuta el agente clásico A*.

    Primero calcula el camino completo y después
    ejecuta las acciones que forman parte del plan.

    Devuelve un diccionario con las métricas obtenidas.
    """

    env = create_environment()
    agent = AStarAgent()

    attempts = 0

    # Inicio de la ejecución completa.
    start_time = time.perf_counter()

    # Medimos el tiempo empleado en planificar.
    decision_start = time.perf_counter()

    actions = agent.plan(env)

    decision_time = time.perf_counter() - decision_start

    # Ejecutamos el plan si existe un camino.
    if actions is not None:

        for action in actions:

            if env.is_goal():
                break

            attempts += 1
            env.move(action)

    total_time = time.perf_counter() - start_time

    # Almacenamos las métricas para compararlas posteriormente.
    return {
        "agent": "A*",
        "success": env.is_goal(),
        "attempts": attempts,
        "steps": env.steps,
        "invalid_actions": env.invalid_actions,
        "decision_time": decision_time,
        "total_time": total_time
    }


def run_llm(max_attempts=30):
    """
    Ejecuta el agente basado en LLM.

    El agente decide una acción en cada iteración
    y recibe una observación sobre el resultado.

    La ejecución termina al alcanzar el objetivo
    o superar el límite de intentos.
    """

    env = create_environment()
    agent = LLMAgent()

    attempts = 0
    total_decision_time = 0

    start_time = time.perf_counter()

    while not env.is_goal() and attempts < max_attempts:

        attempts += 1

        # Guardamos la posición antes de ejecutar la acción.
        previous_position = env.position

        # PERCEPCIÓN Y DECISIÓN:
        # Consultamos al modelo y medimos su latencia.
        decision_start = time.perf_counter()

        action = agent.decide(env)

        decision_time = (
            time.perf_counter() - decision_start
        )

        total_decision_time += decision_time

        # ACCIÓN:
        # El entorno ejecuta o rechaza el movimiento.
        success = env.move(action)

        # OBSERVACIÓN:
        # El agente recibe información sobre lo ocurrido.
        agent.observe(
            previous_position=previous_position,
            action=action,
            new_position=env.position,
            success=success
        )

    total_time = time.perf_counter() - start_time

    # Utilizamos las mismas métricas que para A*.
    return {
        "agent": f"LLM ({agent.model})",
        "success": env.is_goal(),
        "attempts": attempts,
        "steps": env.steps,
        "invalid_actions": env.invalid_actions,
        "decision_time": total_decision_time,
        "total_time": total_time
    }


def show_comparison(astar_results, llm_results):
    """
    Muestra una tabla comparativa de ambos agentes.

    Permite visualizar las diferencias en eficacia,
    eficiencia, errores y tiempo de ejecución.
    """

    print("\n" + "=" * 68)
    print("AGENT COMPARISON")
    print("=" * 68)

    print(f"{'Metric':<30}{'A*':>18}{'LLM':>20}")

    print("-" * 68)

    # Métricas relacionadas con la navegación.
    metrics = [
        ("Goal reached", "success"),
        ("Total attempts", "attempts"),
        ("Valid movements", "steps"),
        ("Invalid actions", "invalid_actions")
    ]

    for label, key in metrics:

        astar_value = str(astar_results[key])
        llm_value = str(llm_results[key])

        print(
            f"{label:<30}"
            f"{astar_value:>18}"
            f"{llm_value:>20}"
        )

    # Métricas relacionadas con el tiempo.
    time_metrics = [
        ("Decision time (s)", "decision_time"),
        ("Total time (s)", "total_time")
    ]

    for label, key in time_metrics:

        print(
            f"{label:<30}"
            f"{astar_results[key]:>18.6f}"
            f"{llm_results[key]:>20.6f}"
        )

    print("=" * 68)


def main():
    """
    Ejecuta ambos agentes de forma independiente
    y presenta una comparación de sus resultados.
    """

    print("Running A* agent...")
    astar_results = run_astar()

    print("Running LLM agent...")
    llm_results = run_llm()

    show_comparison(
        astar_results,
        llm_results
    )


if __name__ == "__main__":
    main()