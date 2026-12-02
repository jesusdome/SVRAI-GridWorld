"""
Agente de navegación basado en un modelo de lenguaje (LLM).

Utiliza Ollama para consultar un modelo de lenguaje local
y decidir qué acción realizar dentro de GridWorld.

El agente dispone de una memoria de sus acciones recientes
y de las observaciones obtenidas tras ejecutarlas.
"""

import json
import urllib.request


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
        memory_size=10
    ):
        """
        Inicializa la configuración del agente.

        Parámetros:
            model: modelo utilizado en Ollama.
            temperature: aleatoriedad de las respuestas.
            memory_size: número máximo de acciones recientes
                         que se incluyen en el prompt.
        """

        self.model = model
        self.temperature = temperature
        self.memory_size = memory_size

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