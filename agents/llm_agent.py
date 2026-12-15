"""
Agente de navegación basado en un modelo de lenguaje (LLM).

Utiliza Ollama para consultar un modelo de lenguaje local
y decidir qué acción realizar dentro de GridWorld.

El agente dispone de una memoria de sus acciones recientes
y de las observaciones obtenidas tras ejecutarlas.
"""

import json
import urllib.request


# Ejemplos resueltos fijos, distintos de los tableros de evaluación.
# No contienen información sobre el escenario real que se está ejecutando.
FEW_SHOT_EXAMPLES = """Worked examples (illustrations only; these are not the current environment).
Positions use zero-based (row, column) coordinates.

Example 1: a detour around obstacles.
Grid: 4 rows, 4 columns. Current position: (1, 0). Goal: (1, 3).
Obstacles: [(1, 1), (2, 1)].
A valid route is UP to (0, 0), RIGHT to (0, 1), RIGHT to (0, 2),
RIGHT to (0, 3), DOWN to (1, 3).
Only the first action should be returned, not the whole route.
Answer: UP

Example 2: a new obstacle blocks the direct path.
Grid: 3 rows, 4 columns. Current position: (1, 1). Goal: (1, 3).
Obstacles after the change: [(0, 1), (1, 2)].
A valid route is DOWN to (2, 1), RIGHT to (2, 2), RIGHT to (2, 3),
UP to (1, 3).
Only the first action should be returned.
Answer: DOWN

Use the examples to understand the task. Now choose an action for the
actual environment described below, not for either example.
"""


class LLMAgent:
    """
    Agente que toma decisiones de navegación mediante un LLM.

    Sigue un ciclo de percepción, decisión, acción y
    observación, utilizando la experiencia reciente para
    intentar evitar errores y mejorar sus decisiones.
    """

    def __init__(
        self,
        model="qwen2.5:3b",
        temperature=0.0,
        memory_size=10,
        prompt_mode="baseline"
    ):
        """
        Inicializa la configuración del agente.

        Parámetros:
            model: modelo utilizado en Ollama.
            temperature: aleatoriedad de las respuestas.
            memory_size: número máximo de acciones recientes
                         que se incluyen en el prompt.
            prompt_mode: prompt original o con ejemplos resueltos.
        """

        self.model = model
        self.temperature = temperature
        self.memory_size = memory_size

        # La configuración original sigue siendo la opción por defecto.
        if prompt_mode not in ("baseline", "few-shot"):
            raise ValueError("Unknown prompt mode")
        self.prompt_mode = prompt_mode

        # Dirección de la API local de Ollama.
        self.url = "http://localhost:11434/api/generate"

        # Historial de acciones y observaciones.
        self.history = []

    def build_prompt(self, env):
        """
        Construye el prompt que recibirá el modelo.

        Incluye el estado actual del entorno, las reglas
        de movimiento y la experiencia reciente del agente.
        """

        obstacles = sorted(env.obstacles)

        # Recuperamos únicamente las observaciones recientes
        # para evitar que el prompt crezca indefinidamente.
        recent_history = self.history[-self.memory_size:]

        if recent_history:
            history_text = "\n".join(recent_history)
        else:
            history_text = "No previous actions."

        prompt = f"""
You are a navigation agent in a GridWorld environment.

Environment size: {env.rows} rows and {env.cols} columns.
Current position: {env.position}
Goal position: {env.goal}
Obstacles: {obstacles}

Positions are represented as (row, column).
Coordinates start at 0.

Movement rules:
- UP: decrease the row by 1.
- DOWN: increase the row by 1.
- LEFT: decrease the column by 1.
- RIGHT: increase the column by 1.

You cannot move outside the grid or through obstacles.

Previous actions and observations:
{history_text}

Use previous observations to avoid repeating mistakes.
Try to avoid unnecessary revisits to previous positions.

Your objective is to reach the goal using as few
movements as possible.

Choose the next action.
Return only one action: UP, DOWN, LEFT or RIGHT.
"""

        if self.prompt_mode == "few-shot":
            prompt = FEW_SHOT_EXAMPLES + "\n" + prompt

        return prompt.strip()

    def decide(self, env):
        """
        Consulta al LLM para obtener la siguiente acción.

        El modelo recibe el estado actual del entorno
        y el historial de observaciones.

        La función devuelve la acción sin corregirla.
        GridWorld será responsable de validarla.
        """

        prompt = self.build_prompt(env)

        # Configuración de la petición a Ollama.
        data = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature
            }
        }

        # Convertimos la petición a formato JSON.
        body = json.dumps(data).encode("utf-8")

        request = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        # Enviamos la petición y recibimos la respuesta.
        with urllib.request.urlopen(
            request, timeout=120
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        # Normalizamos el texto devuelto por el modelo,
        # pero no modificamos la decisión que ha tomado.
        return result["response"].strip().upper()

    def observe(
        self,
        previous_position,
        action,
        new_position,
        success
    ):
        """
        Registra el resultado de una acción ejecutada.

        Si el movimiento es válido, guarda la nueva posición.

        Si es inválido, informa de que el movimiento
        ha fallado y la posición no ha cambiado.
        """

        if success:
            observation = (
                f"From {previous_position}, action {action} "
                f"was successful. New position: {new_position}."
            )

        else:
            observation = (
                f"From {previous_position}, action {action} "
                f"was INVALID. Position remains {new_position}."
            )

        # Guardamos la observación en la memoria del agente.
        self.history.append(observation)

    def reset(self):
        """
        Elimina el historial de acciones anteriores.

        Permite iniciar un nuevo experimento sin información
        procedente de simulaciones anteriores.
        """

        self.history.clear()