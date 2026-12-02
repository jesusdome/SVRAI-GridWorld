"""
Agente LLM mejorado mediante información explícita
sobre los movimientos válidos del entorno.

Esta variante reutiliza el agente LLM original,
manteniendo el mismo modelo, temperatura y memoria.

La principal diferencia consiste en proporcionar
al modelo las acciones accesibles desde su posición.
"""

from agents.llm_agent import LLMAgent


class LLMImprovedAgent(LLMAgent):
    """
    Variante mejorada del agente basado en LLM.

    Hereda las funcionalidades del agente original
    y amplía el prompt con información sobre los
    movimientos válidos desde la posición actual.
    """

    def get_valid_actions(self, env):
        """
        Obtiene las acciones válidas desde la posición
        actual del agente.

        No calcula un camino hasta el objetivo.
        Únicamente comprueba qué movimientos inmediatos
        respetan los obstáculos y límites del tablero.
        """

        valid_actions = []

        # Obtenemos las coordenadas actuales del agente.
        row, col = env.position

        # Recorremos las cuatro acciones posibles.
        for action, (dr, dc) in env.ACTIONS.items():

            # Calculamos la posición resultante.
            new_position = (
                row + dr,
                col + dc
            )

            # Comprobamos si la posición es accesible.
            if env.is_valid_position(new_position):

                valid_actions.append(action)

        return valid_actions

    def build_prompt(self, env):
        """
        Construye una versión ampliada del prompt original.

        Conserva toda la información del agente base
        y añade las acciones válidas disponibles.

        La decisión final sigue correspondiendo al LLM.
        """

        # Recuperamos el prompt del agente original.
        original_prompt = super().build_prompt(env)

        # Calculamos los movimientos disponibles.
        valid_actions = self.get_valid_actions(env)

        # Convertimos las acciones a una cadena de texto.
        actions_text = ", ".join(valid_actions)

        if not valid_actions:
            actions_text = "None"

        # Añadimos información explícita sobre las
        # acciones válidas desde la posición actual.
        additional_information = f"""

Valid actions from your current position: {actions_text}.

Choose one of these valid actions.

Return only one action: UP, DOWN, LEFT or RIGHT.
"""

        return (
            original_prompt
            + additional_information
        ).strip()