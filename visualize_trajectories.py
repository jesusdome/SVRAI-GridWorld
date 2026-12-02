"""
Visualización de las trayectorias experimentales.

Este programa recupera las trayectorias almacenadas
en los archivos CSV definitivos y representa los
movimientos realizados por los tres agentes.

Permite visualizar los caminos recorridos, las posiciones
visitadas repetidamente y los obstáculos dinámicos.

No ejecuta nuevas simulaciones ni modifica los resultados.
"""

import json

from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from scenarios import SCENARIOS


# -------------------------------------------------
# CONFIGURACIÓN GENERAL
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "analysis"

FILES = {
    "A*": "final_astar.csv",
    "LLM Baseline": "final_llm.csv",
    "LLM Improved": "final_llm_improved.csv"
}


def load_trajectory(filename, scenario_id, repetition):
    """
    Recupera una ejecución experimental concreta.

    Parámetros:
        filename: archivo CSV del agente.
        scenario_id: identificador del escenario.
        repetition: número de repetición experimental.

    Devuelve:
        Una fila del CSV con las métricas y la trayectoria.
    """

    df = pd.read_csv(RESULTS_DIR / filename)

    # Seleccionamos el escenario y la repetición deseados.
    selected = df[
        (df["scenario"] == scenario_id)
        & (df["repetition"] == repetition)
    ]

    # Comprobamos que exista exactamente una ejecución
    # que cumpla las condiciones solicitadas.
    if len(selected) != 1:

        raise ValueError(
            f"Invalid experiment selection: "
            f"{filename}, {scenario_id}, {repetition}"
        )

    return selected.iloc[0]


def draw_trajectory(ax, config, result, agent_name):
    """
    Representa el tablero y la trayectoria de un agente.

    Parámetros:
        ax: eje de Matplotlib donde se dibuja el tablero.
        config: configuración inicial del escenario.
        result: resultados de la ejecución experimental.
        agent_name: nombre del agente representado.
    """

    rows = config["rows"]
    cols = config["cols"]

    start = config["start"]
    goal = config["goal"]

    obstacles = set(config["obstacles"])

    # Convertimos la trayectoria almacenada como JSON
    # en una lista de posiciones de Python.
    trajectory = [
        tuple(position)
        for position in json.loads(result["trajectory"])
    ]

    # Counter permite contar cuántas veces aparece
    # cada posición dentro de la trayectoria.
    visits = Counter(trajectory)

    final_position = trajectory[-1]

    # Comprobamos si realmente se introdujo el obstáculo.
    obstacle_added = bool(result["obstacle_added"])

    dynamic_obstacle = (
        config["new_obstacle"]
        if obstacle_added
        else None
    )

    # -------------------------------------------------
    # 1. REPRESENTACIÓN DEL TABLERO
    # -------------------------------------------------

    for row in range(rows):

        for col in range(cols):

            position = (row, col)

            # Color predeterminado de las casillas libres.
            color = "#f8fafc"

            if position in obstacles:
                color = "#64748b"

            elif position == dynamic_obstacle:
                color = "#dc2626"

            elif position == goal:
                color = "#86efac"

            elif position == start:
                color = "#bfdbfe"

            elif position in visits:
                color = "#dbeafe"

            # Dibujamos una casilla del tablero.
            rectangle = Rectangle(
                (col - 0.5, row - 0.5),
                width=1,
                height=1,
                facecolor=color,
                edgecolor="#cbd5e1",
                linewidth=1
            )

            ax.add_patch(rectangle)

    # -------------------------------------------------
    # 2. REPRESENTACIÓN DE LA TRAYECTORIA
    # -------------------------------------------------

    # Matplotlib utiliza coordenadas (x, y).
    # En nuestro entorno las posiciones se representan
    # como (fila, columna), por lo que debemos invertirlas.
    x = [position[1] for position in trajectory]
    y = [position[0] for position in trajectory]

    ax.plot(
        x,
        y,
        color="#2563eb",
        linewidth=2.5,
        marker="o",
        markersize=3,
        zorder=3
    )

    # -------------------------------------------------
    # 3. REPRESENTACIÓN DE LAS REVISITAS
    # -------------------------------------------------

    for position, count in visits.items():

        # Solo mostramos las casillas que han sido
        # visitadas más de una vez.
        if count > 1:

            row, col = position

            ax.text(
                col + 0.25,
                row + 0.25,
                str(count),
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                fontweight="bold",
                bbox={
                    "boxstyle": "circle,pad=0.25",
                    "facecolor": "#d97706",
                    "edgecolor": "white"
                },
                zorder=5
            )

    # -------------------------------------------------
    # 4. POSICIONES ESPECIALES
    # -------------------------------------------------

    # S identifica la posición inicial.
    ax.text(
        start[1] - 0.25,
        start[0] - 0.25,
        "S",
        ha="center",
        va="center",
        fontweight="bold",
        color="#1e40af",
        zorder=6
    )

    # G identifica el objetivo.
    ax.text(
        goal[1] - 0.25,
        goal[0] - 0.25,
        "G",
        ha="center",
        va="center",
        fontweight="bold",
        color="#166534",
        zorder=6
    )

    # Marcamos el obstáculo introducido dinámicamente.
    if dynamic_obstacle is not None:

        ax.text(
            dynamic_obstacle[1],
            dynamic_obstacle[0],
            "X",
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold",
            color="white",
            zorder=6
        )

        # Recuperamos la posición del agente cuando
        # apareció el nuevo obstáculo.
        change_position = trajectory[
            config["obstacle_step"]
        ]

        # Marcamos dicha posición mediante un rombo.
        ax.scatter(
            change_position[1],
            change_position[0],
            marker="D",
            s=110,
            facecolors="none",
            edgecolors="#9333ea",
            linewidths=2,
            zorder=7
        )

    # Marcamos la posición final del agente.
    ax.scatter(
        final_position[1],
        final_position[0],
        s=180,
        facecolors="none",
        edgecolors="#0f172a",
        linewidths=2.5,
        zorder=8
    )

    # -------------------------------------------------
    # 5. CONFIGURACIÓN VISUAL
    # -------------------------------------------------

    success = bool(result["success"])

    status = "Success" if success else "Failure"

    ax.set_title(
        f"{agent_name}\n"
        f"{status} | Steps: {result['steps']}\n"
        f"Invalid: {result['invalid_actions']} | "
        f"Revisits: {result['revisited_positions']}",
        fontsize=11,
        fontweight="bold",
        pad=12
    )

    ax.set_xlim(-0.5, cols - 0.5)

    # Invertimos el eje vertical para que la fila 0
    # aparezca en la parte superior del tablero.
    ax.set_ylim(rows - 0.5, -0.5)

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))

    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    # Todas las casillas deben ser cuadradas.
    ax.set_aspect("equal")


def plot_comparison(scenario_id="D1", repetition=1):
    """
    Genera una figura comparativa de los tres agentes.

    Todos los agentes se representan utilizando
    el mismo escenario y número de repetición.
    """

    config = SCENARIOS[scenario_id]

    # Creamos una figura con tres tableros.
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6)
    )

    for ax, (agent_name, filename) in zip(
        axes,
        FILES.items()
    ):

        # Recuperamos los datos reales del experimento.
        result = load_trajectory(
            filename,
            scenario_id,
            repetition
        )

        # Dibujamos la trayectoria correspondiente.
        draw_trajectory(
            ax,
            config,
            result,
            agent_name
        )

    # -------------------------------------------------
    # LEYENDA COMÚN
    # -------------------------------------------------

    legend_elements = [

        Line2D(
            [0], [0],
            color="#2563eb",
            linewidth=2.5,
            label="Trajectory"
        ),

        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="#d97706",
            markeredgecolor="white",
            markersize=10,
            label="Repeated visits"
        ),

        Rectangle(
            (0, 0), 1, 1,
            facecolor="#64748b",
            label="Initial obstacle"
        ),

        Rectangle(
            (0, 0), 1, 1,
            facecolor="#dc2626",
            label="Dynamic obstacle"
        ),

        Line2D(
            [0], [0],
            marker="D",
            color="none",
            markerfacecolor="none",
            markeredgecolor="#9333ea",
            markersize=8,
            label="Position at change"
        ),

        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="#0f172a",
            markersize=10,
            label="Final position"
        )
    ]

    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=3,
        frameon=False
    )

    fig.suptitle(
        f"Trajectory Comparison - {scenario_id}\n"
        f"{config['name']} | Repetition {repetition}",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0.13, 1, 0.88]
    )

    # Creamos la carpeta de salida si no existe.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"trajectories_{scenario_id}_rep{repetition}"
    )

    # Guardamos las figuras en formato PNG y PDF.
    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Trajectory comparison saved: {filename}"
    )


def main():
    """
    Genera las comparaciones de trayectorias de los
    cinco escenarios experimentales.
    """

    for scenario_id in SCENARIOS:

        plot_comparison(
            scenario_id=scenario_id,
            repetition=1
        )

    print("\nTrajectory visualization completed.")
    print(f"Figures saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()