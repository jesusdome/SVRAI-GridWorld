"""
Análisis de los resultados experimentales del proyecto SVRAI.

Este programa carga los resultados definitivos de los tres
agentes, calcula estadísticas descriptivas y genera gráficas
comparativas para su posterior inclusión en la memoria.

No ejecuta nuevas simulaciones ni modifica los resultados
originales.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# -------------------------------------------------
# CONFIGURACIÓN GENERAL
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "analysis"

FILES = [
    "final_astar.csv",
    "final_llm.csv",
    "final_llm_improved.csv"
]

AGENTS = [
    "astar",
    "llm",
    "llm_improved"
]

SCENARIOS = [
    "S1",
    "S2",
    "S3",
    "D1",
    "D2"
]

AGENT_LABELS = {
    "astar": "A*",
    "llm": "LLM Baseline",
    "llm_improved": "LLM Improved"
}

COLORS = [
    "#64748b",
    "#2563eb",
    "#0d9488"
]


def load_results():
    """
    Carga y combina los tres archivos CSV definitivos.

    Los resultados originales permanecen intactos.
    Todas las operaciones se realizan sobre una copia
    de los datos almacenada en memoria.
    """

    dataframes = []

    for filename in FILES:

        path = RESULTS_DIR / filename

        df = pd.read_csv(path)

        dataframes.append(df)

    # Combinamos las filas de los tres archivos.
    results = pd.concat(
        dataframes,
        ignore_index=True
    )

    return results


def validate_results(df):
    """
    Comprueba que los resultados experimentales están
    completos y que las métricas básicas son coherentes.
    """

    if len(df) != 75:
        raise ValueError(
            "Expected 75 experimental results."
        )

    # Comprobamos que no existan experimentos duplicados.
    duplicated = df.duplicated(
        subset=[
            "agent_type",
            "scenario",
            "repetition"
        ]
    )

    if duplicated.any():
        raise ValueError("Duplicated experiments found.")

    # Cada combinación debe tener cinco repeticiones.
    for agent in AGENTS:

        for scenario in SCENARIOS:

            group = df[
                (df["agent_type"] == agent)
                & (df["scenario"] == scenario)
            ]

            if len(group) != 5:
                raise ValueError(
                    f"Invalid number of repetitions: "
                    f"{agent}, {scenario}"
                )

    # Los intentos deben corresponder a la suma de
    # movimientos válidos y acciones inválidas.
    valid_counts = (
        df["attempts"]
        == df["steps"] + df["invalid_actions"]
    )

    if not valid_counts.all():
        raise ValueError("Inconsistent action metrics.")

    print("Experimental results validated successfully.")


def calculate_statistics(df, group_columns):
    """
    Calcula estadísticas agrupadas por agente o escenario.

    La tasa de éxito se expresa como porcentaje.

    Las desviaciones respecto al óptimo solo se calculan
    utilizando las ejecuciones en las que son aplicables.
    Pandas ignora automáticamente los valores ausentes.
    """

    summary = df.groupby(group_columns).agg(

        experiments=("success", "size"),

        successes=("success", "sum"),

        success_rate=("success", "mean"),

        total_attempts=("attempts", "sum"),

        total_steps=("steps", "sum"),

        total_invalid_actions=("invalid_actions", "sum"),

        mean_steps=("steps", "mean"),

        mean_invalid_actions=("invalid_actions", "mean"),

        mean_revisits=("revisited_positions", "mean"),

        mean_unique_positions=("unique_positions", "mean"),

        mean_time=("total_time", "mean"),

        std_time=("total_time", "std"),

        mean_path_deviation=("path_deviation", "mean"),

        mean_recovery_deviation=("recovery_deviation", "mean")
    )

    # Convertimos la tasa de éxito a porcentaje.
    summary["success_rate"] *= 100

    # Calculamos el porcentaje de acciones inválidas
    # respecto al total de intentos realizados.
    summary["invalid_action_rate"] = (
        100
        * summary["total_invalid_actions"]
        / summary["total_attempts"]
    )

    return summary.reset_index()


def calculate_recovery_statistics(df):
    """
    Analiza la recuperación en escenarios dinámicos.

    Solo considera las simulaciones en las que el
    nuevo obstáculo apareció realmente.
    """

    dynamic = df[
        df["obstacle_added"] == True
    ].copy()

    summary = dynamic.groupby(
        ["agent_type", "scenario"]
    ).agg(

        dynamic_events=("success", "size"),

        successful_recoveries=("success", "sum"),

        recovery_rate=("success", "mean"),

        mean_steps_after_change=(
            "steps_after_change",
            "mean"
        ),

        mean_attempts_after_change=(
            "attempts_after_change",
            "mean"
        )
    )

    summary["recovery_rate"] *= 100

    return summary.reset_index()


def plot_metric(
    summary,
    metric,
    title,
    ylabel,
    filename,
    percentage=False,
    logarithmic=False
):
    """
    Genera una gráfica de barras agrupadas.

    Cada grupo representa un escenario y cada barra
    corresponde a uno de los tres agentes.

    Parámetros:
        summary: estadísticas por agente y escenario.
        metric: columna que se desea representar.
        title: título de la gráfica.
        ylabel: etiqueta del eje vertical.
        filename: nombre del archivo de salida.
        percentage: indica si la métrica es porcentual.
        logarithmic: utiliza escala logarítmica.
    """

    # Transformamos los datos para que cada agente
    # corresponda a una columna de la gráfica.
    data = summary.pivot(
        index="scenario",
        columns="agent_type",
        values=metric
    )

    # Establecemos un orden consistente.
    data = data.reindex(
        index=SCENARIOS,
        columns=AGENTS
    )

    data = data.rename(
        columns=AGENT_LABELS
    )

    ax = data.plot(
        kind="bar",
        figsize=(10, 6),
        color=COLORS,
        width=0.75
    )

    ax.set_title(title)
    ax.set_xlabel("Scenario")
    ax.set_ylabel(ylabel)

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.legend(title="Agent")

    # Los porcentajes se representan entre 0 y 100.
    if percentage:
        ax.set_ylim(0, 110)

    # La escala logarítmica permite visualizar
    # diferencias temporales de varios órdenes
    # de magnitud entre A* y los agentes LLM.
    if logarithmic:
        ax.set_yscale("log")

    fig = ax.get_figure()

    fig.tight_layout()

    # Guardamos una versión PNG de alta resolución.
    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Guardamos también una versión vectorial en PDF,
    # especialmente apropiada para documentos LaTeX.
    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def generate_plots(summary):
    """
    Genera las principales gráficas comparativas
    de la evaluación experimental.
    """

    plot_metric(
        summary,
        metric="success_rate",
        title="Success Rate by Scenario",
        ylabel="Success rate (%)",
        filename="success_rate",
        percentage=True
    )

    plot_metric(
        summary,
        metric="mean_invalid_actions",
        title="Mean Invalid Actions by Scenario",
        ylabel="Mean invalid actions",
        filename="invalid_actions"
    )

    plot_metric(
        summary,
        metric="invalid_action_rate",
        title="Invalid Action Rate by Scenario",
        ylabel="Invalid actions (%)",
        filename="invalid_action_rate",
        percentage=True
    )

    plot_metric(
        summary,
        metric="mean_revisits",
        title="Mean Revisited Positions by Scenario",
        ylabel="Mean revisits",
        filename="revisited_positions"
    )

    plot_metric(
        summary,
        metric="mean_unique_positions",
        title="Mean Unique Positions by Scenario",
        ylabel="Mean unique positions",
        filename="unique_positions"
    )

    plot_metric(
        summary,
        metric="mean_time",
        title="Mean Execution Time by Scenario",
        ylabel="Execution time (seconds, log scale)",
        filename="execution_time",
        logarithmic=True
    )


def main():
    """
    Coordina el proceso completo de análisis.

    Carga los resultados, valida los datos, calcula
    las estadísticas y genera los archivos de salida.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Cargamos los resultados definitivos.
    df = load_results()

    # 2. Validamos los experimentos.
    validate_results(df)

    # 3. Calculamos las estadísticas globales.
    global_summary = calculate_statistics(
        df,
        ["agent_type"]
    )

    # 4. Calculamos las estadísticas por escenario.
    scenario_summary = calculate_statistics(
        df,
        ["agent_type", "scenario"]
    )

    # 5. Analizamos la recuperación dinámica.
    recovery_summary = calculate_recovery_statistics(
        df
    )

    # 6. Guardamos las tablas estadísticas.
    global_summary.to_csv(
        OUTPUT_DIR / "global_summary.csv",
        index=False
    )

    scenario_summary.to_csv(
        OUTPUT_DIR / "scenario_summary.csv",
        index=False
    )

    recovery_summary.to_csv(
        OUTPUT_DIR / "recovery_summary.csv",
        index=False
    )

    # 7. Generamos las gráficas.
    generate_plots(scenario_summary)

    # 8. Mostramos un resumen por consola.
    print("\nGLOBAL EXPERIMENTAL RESULTS\n")

    columns = [
        "agent_type",
        "experiments",
        "success_rate",
        "mean_invalid_actions",
        "mean_revisits",
        "mean_time"
    ]

    print(
        global_summary[columns].to_string(
            index=False
        )
    )

    print("\nAnalysis completed successfully.")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()