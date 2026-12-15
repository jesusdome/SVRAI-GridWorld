"""
Sistema de experimentación automática del proyecto SVRAI.

Permite ejecutar los agentes A* y LLM sobre diferentes
escenarios, realizar múltiples repeticiones y almacenar
las métricas obtenidas en un archivo CSV.

Los resultados podrán utilizarse posteriormente para
realizar análisis estadísticos y generar gráficas.
"""

import argparse
import csv
from pathlib import Path

from scenarios import SCENARIOS
from compare_dynamic_agents import run_dynamic


def run_experiments(
    scenario_ids,
    agent_types,
    repetitions,
    max_attempts,
    output_file,
    prompt_mode="baseline",
    model="qwen2.5:3b"
):
    """
    Ejecuta un conjunto de experimentos de forma automática.

    Parámetros:
        scenario_ids: escenarios que se van a evaluar.
        agent_types: agentes que participarán.
        repetitions: ejecuciones por agente y escenario.
        max_attempts: límite de intentos por simulación.
        output_file: archivo CSV de resultados.
        prompt_mode: variante del prompt del LLM Baseline.
        model: modelo local de Ollama para el LLM Baseline.
    """

    # -------------------------------------------------
    # 1. PREPARACIÓN DEL EXPERIMENTO
    # -------------------------------------------------

    if prompt_mode not in ("baseline", "few-shot"):
        raise ValueError("Unknown prompt mode")
    if prompt_mode == "few-shot" and any(a != "llm" for a in agent_types):
        raise ValueError("Few-shot is only available for the baseline LLM")

    if model != "qwen2.5:3b" and any(a != "llm" for a in agent_types):
        raise ValueError("Alternative models are only supported for the baseline LLM")

    total_experiments = (
        len(scenario_ids)
        * len(agent_types)
        * repetitions
    )

    completed = 0

    # Creamos la carpeta de resultados si no existe.
    output_path = Path(output_file)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("EXPERIMENTAL EVALUATION")
    print(f"Scenarios: {scenario_ids}")
    print(f"Agents: {agent_types}")
    print(f"Prompt mode: {prompt_mode}")
    print(f"LLM model: {model}")
    print(f"Repetitions: {repetitions}")
    print(f"Maximum attempts: {max_attempts}")
    print(f"Total experiments: {total_experiments}")

    # -------------------------------------------------
    # 2. EJECUCIÓN DE LOS EXPERIMENTOS
    # -------------------------------------------------

    # El modo "x" evita sobrescribir accidentalmente
    # los resultados de experimentos anteriores.
    with open(
        output_path,
        mode="x",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = None

        # Recorremos todos los escenarios seleccionados.
        for scenario_id in scenario_ids:

            # Ejecutamos cada agente en el escenario.
            for agent_type in agent_types:

                # Repetimos el experimento tantas veces
                # como se haya especificado.
                for repetition in range(
                    1, repetitions + 1
                ):

                    print(
                        f"\n[{completed + 1}/"
                        f"{total_experiments}] "
                        f"Scenario: {scenario_id} | "
                        f"Agent: {agent_type} | "
                        f"Repetition: {repetition}",
                        flush=True
                    )

                    # Ejecutamos una simulación completa.
                    results = run_dynamic(
                        agent_type=agent_type,
                        max_attempts=max_attempts,
                        scenario_id=scenario_id,
                        prompt_mode=prompt_mode,
                        model=model
                    )

                    # Incorporamos información adicional
                    # para identificar cada experimento.
                    row = {
                        "repetition": repetition,
                        "max_attempts": max_attempts,
                        **results
                    }

                    # Creamos la cabecera del CSV a partir
                    # de las métricas de la primera ejecución.
                    if writer is None:

                        writer = csv.DictWriter(
                            file,
                            fieldnames=list(row.keys())
                        )

                        writer.writeheader()

                    # Guardamos inmediatamente el resultado.
                    writer.writerow(row)

                    # Forzamos la escritura en el archivo
                    # para conservar las ejecuciones anteriores
                    # si se interrumpe el experimento.
                    file.flush()

                    completed += 1

                    # Mostramos un resumen de la simulación.
                    print(
                        f"Success: {results['success']} | "
                        f"Steps: {results['steps']} | "
                        f"Invalid: {results['invalid_actions']} | "
                        f"Time: {results['total_time']:.3f} s"
                    )

    # -------------------------------------------------
    # 3. FINALIZACIÓN
    # -------------------------------------------------

    print("\nExperiments completed.")
    print(f"Completed experiments: {completed}")
    print(f"Results saved in: {output_path}")


def main():
    """
    Permite configurar los experimentos mediante argumentos
    proporcionados desde la terminal.
    """

    parser = argparse.ArgumentParser(
        description="GridWorld experimental evaluation"
    )

    # Escenarios que queremos ejecutar.
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIOS.keys()),
        default=list(SCENARIOS.keys())
    )

    # Agentes que participarán en los experimentos.
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=["astar", "llm", "llm_improved"],
        default=["astar", "llm", "llm_improved"]
    )

    # Número de repeticiones.
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1
    )

    # Número máximo de intentos por simulación.
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=30
    )

    # Archivo en el que se guardarán los resultados.
    parser.add_argument(
        "--output",
        default="results/experiments.csv"
    )

    # Variante experimental del prompt, sin cambiar el agente base.
    parser.add_argument(
        "--prompt-mode",
        choices=["baseline", "few-shot"],
        default="baseline"
    )

    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="Ollama model for the baseline LLM"
    )

    args = parser.parse_args()

    if args.model != "qwen2.5:3b" and args.agents != ["llm"]:
        parser.error("--model with an alternative model requires --agents llm")

    if args.prompt_mode == "few-shot" and args.agents != ["llm"]:
        parser.error("--prompt-mode few-shot requires --agents llm")

    # Validamos que los parámetros sean positivos.
    if args.repetitions <= 0:
        parser.error("Repetitions must be greater than zero.")

    if args.max_attempts <= 0:
        parser.error("Maximum attempts must be greater than zero.")

    # Lanzamos los experimentos con la configuración indicada.
    run_experiments(
        scenario_ids=args.scenarios,
        agent_types=args.agents,
        repetitions=args.repetitions,
        max_attempts=args.max_attempts,
        output_file=args.output,
        prompt_mode=args.prompt_mode,
        model=args.model
    )


if __name__ == "__main__":
    main()