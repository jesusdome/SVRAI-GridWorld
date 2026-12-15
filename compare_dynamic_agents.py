"""
Comparación de agentes en un entorno GridWorld dinámico.

Ejecuta A* y LLM bajo las mismas condiciones iniciales
e introduce un obstáculo inesperado durante la navegación.

El objetivo es comparar su capacidad para adaptarse
a los cambios del entorno y alcanzar la meta.
"""

import time
import json

from compare_agents import show_comparison
from scenarios import SCENARIOS, create_scenario
from agents.astar_agent import AStarAgent
from agents.llm_agent import LLMAgent
from agents.llm_improved_agent import LLMImprovedAgent


def run_dynamic(
    agent_type, max_attempts=30, scenario_id="D1", prompt_mode="baseline",
    model="qwen2.5:3b"
):
    """
    Ejecuta una simulación dinámica con el agente indicado.

    Parámetros:
        agent_type: tipo de agente, "astar" o "llm".
        max_attempts: número máximo de acciones permitidas.
        scenario_id: identificador del escenario experimental.
        prompt_mode: variante del prompt para el LLM Baseline.
        model: modelo local de Ollama para el LLM Baseline.

    Devuelve:
        Diccionario con las métricas de la simulación.
    """

    # -------------------------------------------------
    # 1. CREACIÓN DEL ENTORNO Y DEL AGENTE
    # -------------------------------------------------

    # Recuperamos la configuración del escenario seleccionado.
    if prompt_mode not in ("baseline", "few-shot"):
        raise ValueError("Unknown prompt mode")
    if prompt_mode == "few-shot" and agent_type != "llm":
        raise ValueError("Few-shot is only available for the baseline LLM")

    config = SCENARIOS[scenario_id]

    # Creamos una instancia independiente del entorno.
    env = create_scenario(scenario_id)

    if agent_type == "astar":

        agent = AStarAgent()
        agent_name = "A*"

    elif agent_type == "llm":

        agent = LLMAgent(model=model, prompt_mode=prompt_mode)
        agent_name = f"LLM ({agent.model})"
        if prompt_mode == "few-shot":
            agent_name = f"LLM Few-shot ({agent.model})"

    elif agent_type == "llm_improved":

        agent = LLMImprovedAgent()
        agent_name = f"LLM Improved ({agent.model})"

    else:

        raise ValueError("Unknown agent type")

    # -------------------------------------------------
    # 2. CONFIGURACIÓN DEL CAMBIO DINÁMICO
    # -------------------------------------------------

    # Obtenemos la configuración del cambio dinámico.
    # En los escenarios estáticos estos valores serán None.
    obstacle_step = config["obstacle_step"]
    new_obstacle = config["new_obstacle"]

    # Controlamos si el cambio se ha intentado realizar
    # y si el obstáculo se ha añadido correctamente.
    change_processed = False
    obstacle_added = False

    position_at_change = None
    attempts_at_change = None

    # -------------------------------------------------
    # 3. INICIALIZACIÓN DE LAS MÉTRICAS
    # -------------------------------------------------

    attempts = 0
    total_decision_time = 0
    planning_calls = 0


    # A* mantiene un plan pendiente de ejecución.
    # El LLM decide individualmente cada acción.
    plan = None

    start_time = time.perf_counter()


    # Registramos todas las posiciones recorridas por el agente.
    # La trayectoria comienza en la posición inicial.
    trajectory = [env.position]

    # Conjunto de posiciones diferentes visitadas.
    visited_positions = {env.position}

    # Número de movimientos hacia posiciones ya visitadas.
    revisited_positions = 0

    # Número de respuestas que no corresponden a una
    # de las cuatro acciones reconocidas por el entorno.
    invalid_format_actions = 0

    # Historial completo de acciones y sus resultados.
    action_log = []


    # -------------------------------------------------
    # 4. CICLO PRINCIPAL DE LA SIMULACIÓN
    # -------------------------------------------------

    while not env.is_goal() and attempts < max_attempts:

        # ---------------------------------------------
        # 4.1. INTRODUCCIÓN DEL NUEVO OBSTÁCULO
        # ---------------------------------------------

        if (obstacle_step is not None and env.steps == obstacle_step and not change_processed):

            # Intentamos introducir el obstáculo una sola vez.
            change_processed = True

            obstacle_added = env.add_obstacle(new_obstacle)

            if obstacle_added:

                position_at_change = env.position
                attempts_at_change = attempts

                if agent_type == "astar":

                    # Invalidamos el plan anterior para
                    # obligar a A* a calcular uno nuevo.
                    plan = None

                else:

                    # Informamos al LLM del cambio, sin
                    # proporcionarle la solución correcta.
                    agent.history.append(
                        f"The environment has changed. "
                        f"A new obstacle appeared at "
                        f"{new_obstacle}."
                    )

        # ---------------------------------------------
        # 4.2. PLANIFICACIÓN O TOMA DE DECISIONES
        # ---------------------------------------------

        decision_start = time.perf_counter()

        if agent_type == "astar":

            # A* solo planifica al comenzar o cuando
            # se invalida el camino que estaba siguiendo.
            if plan is None:

                plan = agent.plan(env)
                planning_calls += 1

                # Si no existe un camino, termina
                # la simulación sin alcanzar la meta.
                if plan is None:
                    total_decision_time += (
                        time.perf_counter() - decision_start
                    )
                    break

            if not plan:
                total_decision_time += (
                    time.perf_counter() - decision_start
                )
                break

            # Obtenemos la siguiente acción del plan.
            action = plan.pop(0)

        else:

            # El LLM observa el estado actualizado
            # y selecciona la siguiente acción.
            action = agent.decide(env)

        total_decision_time += (
            time.perf_counter() - decision_start
        )

        # ---------------------------------------------
        # 4.3. EJECUCIÓN DE LA ACCIÓN
        # ---------------------------------------------

        attempts += 1

        previous_position = env.position

        # GridWorld valida la acción y actualiza
        # las métricas correspondientes.
        success = env.move(action)


        # Comprobamos si la respuesta tiene un formato reconocido.
        # Una acción desconocida es diferente de un movimiento
        # bloqueado por un obstáculo o por los límites del tablero.
        if action not in env.ACTIONS:
            invalid_format_actions += 1

        # Actualizamos la trayectoria únicamente cuando el
        # agente ha realizado un movimiento válido.
        if success:

            trajectory.append(env.position)

            # Comprobamos si el agente ya había visitado
            # esta posición durante la simulación.
            if env.position in visited_positions:
                revisited_positions += 1

            # Registramos la posición como visitada.
            visited_positions.add(env.position)

        # Almacenamos cada intento, incluyendo los errores.
        action_log.append({
            "attempt": attempts,
            "action": action,
            "previous_position": previous_position,
            "new_position": env.position,
            "valid": success,
            "after_change": obstacle_added
        })

        # ---------------------------------------------
        # 4.4. OBSERVACIÓN DEL RESULTADO
        # ---------------------------------------------

        if agent_type in ("llm", "llm_improved"):

            # El LLM recibe información sobre el
            # resultado de la acción ejecutada.
            agent.observe(
                previous_position=previous_position,
                action=action,
                new_position=env.position,
                success=success
            )

        elif not success:

            # Si una acción de A* deja de ser válida,
            # descartamos el plan para volver a planificar.
            plan = None

    total_time = time.perf_counter() - start_time

    # -------------------------------------------------
    # 5. CÁLCULO DE LAS MÉTRICAS DINÁMICAS
    # -------------------------------------------------

    steps_after_change = None
    attempts_after_change = None
    recovery_successful = None

    # Estas métricas solo tienen sentido cuando
    # el cambio del entorno se ha producido realmente.
    if obstacle_added:

        steps_after_change = env.steps - obstacle_step

        attempts_after_change = (
            attempts - attempts_at_change
        )

        recovery_successful = env.is_goal()


    # -------------------------------------------------
    # CÁLCULO DE LAS REFERENCIAS ÓPTIMAS
    # -------------------------------------------------

    # Utilizamos A* como referencia para calcular
    # la longitud del camino óptimo.
    #
    # Este cálculo se realiza después de medir el tiempo
    # de simulación para no alterar las métricas temporales.

    reference_agent = AStarAgent()
    reference_env = create_scenario(scenario_id)

    optimal_steps = None
    path_deviation = None

    optimal_remaining_steps = None
    recovery_deviation = None

    if obstacle_step is None:

        # En escenarios estáticos calculamos el camino
        # óptimo desde la posición inicial.
        optimal_plan = reference_agent.plan(reference_env)

        if optimal_plan is not None:

            optimal_steps = len(optimal_plan)

            # Solo calculamos la desviación si el agente
            # ha conseguido alcanzar el objetivo.
            if env.is_goal():

                path_deviation = env.steps - optimal_steps

    elif obstacle_added:

        # En escenarios dinámicos calculamos el camino
        # óptimo desde la posición en la que se encontraba
        # el agente cuando apareció el nuevo obstáculo.
        reference_env.position = position_at_change

        reference_env.add_obstacle(new_obstacle)

        optimal_plan = reference_agent.plan(reference_env)

        if optimal_plan is not None:

            optimal_remaining_steps = len(optimal_plan)

            if recovery_successful:

                recovery_deviation = (
                    steps_after_change
                    - optimal_remaining_steps
                )

    # -------------------------------------------------
    # 6. RESULTADOS
    # -------------------------------------------------

    return {
        "agent": agent_name,
        "success": env.is_goal(),
        "attempts": attempts,
        "steps": env.steps,
        "invalid_actions": env.invalid_actions,
        "decision_time": total_decision_time,
        "total_time": total_time,
        "obstacle_added": obstacle_added,
        "position_at_change": position_at_change,
        "steps_after_change": steps_after_change,
        "attempts_after_change": attempts_after_change,
        "recovery_successful": recovery_successful,
        "replans": (
            max(0, planning_calls - 1)
            if agent_type == "astar"
            else None
        ),
        "scenario": scenario_id,
        "final_position": env.position,
        "optimal_steps": optimal_steps,
        "path_deviation": path_deviation,
        "optimal_remaining_steps": optimal_remaining_steps,
        "recovery_deviation": recovery_deviation,
        # Identificación y configuración del agente.
        "agent_type": agent_type,
        "model": getattr(agent, "model", None),
        "temperature": getattr(agent, "temperature", None),
        "memory_size": getattr(agent, "memory_size", None),
        "prompt_mode": (
            prompt_mode if agent_type == "llm"
            else "valid-actions" if agent_type == "llm_improved"
            else None
        ),

        # Métricas relacionadas con la trayectoria.
        "unique_positions": len(visited_positions),
        "revisited_positions": revisited_positions,

        # Clasificación de las acciones inválidas.
        "invalid_format_actions": invalid_format_actions,
        "blocked_actions": (
            env.invalid_actions - invalid_format_actions
        ),

        # Información sobre el evento dinámico.
        "change_processed": change_processed,

        # Historial completo de la ejecución.
        "trajectory": json.dumps(trajectory),
        "action_log": json.dumps(action_log),
    }


def show_dynamic_comparison(astar_results, llm_results):
    """
    Muestra las métricas generales y las relacionadas
    específicamente con los cambios del entorno.
    """

    # Reutilizamos la tabla comparativa del entorno estático.
    show_comparison(astar_results, llm_results)

    print("\n" + "=" * 68)
    print("DYNAMIC ENVIRONMENT COMPARISON")
    print("=" * 68)

    print(f"{'Metric':<30}{'A*':>18}{'LLM':>20}")

    print("-" * 68)

    metrics = [
        ("Obstacle added", "obstacle_added"),
        ("Position at change", "position_at_change"),
        ("Steps after change", "steps_after_change"),
        ("Attempts after change", "attempts_after_change"),
        ("Recovery successful", "recovery_successful"),
        ("Explicit replans", "replans")
    ]

    for label, key in metrics:

        astar_value = astar_results[key]
        llm_value = llm_results[key]

        # Mostramos N/A cuando una métrica no es aplicable.
        if astar_value is None:
            astar_value = "N/A"

        if llm_value is None:
            llm_value = "N/A"

        print(
            f"{label:<30}"
            f"{str(astar_value):>18}"
            f"{str(llm_value):>20}"
        )

    print("=" * 68)


def main():
    """
    Ejecuta ambos agentes en el entorno dinámico
    y presenta una comparación de sus resultados.
    """

    print("Running dynamic A* agent...")
    astar_results = run_dynamic("astar")

    print("Running dynamic LLM agent...")
    llm_results = run_dynamic("llm")

    show_dynamic_comparison(
        astar_results,
        llm_results
    )


if __name__ == "__main__":
    main()