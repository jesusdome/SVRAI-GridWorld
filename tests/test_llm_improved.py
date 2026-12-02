"""
Pruebas unitarias del agente LLM mejorado.

Comprueban que las acciones válidas se calculan
correctamente en entornos estáticos y dinámicos.

Estas pruebas no necesitan consultar Ollama.
"""

import unittest

from scenarios import create_scenario
from agents.llm_improved_agent import LLMImprovedAgent


class TestLLMImprovedAgent(unittest.TestCase):

    def setUp(self):
        """
        Crea un agente nuevo antes de cada prueba.
        """

        self.agent = LLMImprovedAgent()

    def test_initial_valid_actions(self):
        """
        Comprueba los movimientos válidos desde
        la esquina superior izquierda del tablero.
        """

        env = create_scenario("S1")

        actions = self.agent.get_valid_actions(env)

        self.assertEqual(
            set(actions),
            {"DOWN", "RIGHT"}
        )

    def test_obstacle_blocks_action(self):
        """
        Comprueba que un obstáculo elimina una
        acción de la lista de movimientos válidos.
        """

        env = create_scenario("S2")

        env.move("RIGHT")

        actions = self.agent.get_valid_actions(env)

        self.assertEqual(
            set(actions),
            {"DOWN", "LEFT"}
        )

    def test_dynamic_obstacle(self):
        """
        Comprueba que la lista de acciones válidas
        se actualiza al aparecer un nuevo obstáculo.
        """

        env = create_scenario("D1")

        # Desplazamos el agente hasta la posición (2, 1).
        env.move("RIGHT")
        env.move("DOWN")
        env.move("DOWN")

        actions_before = self.agent.get_valid_actions(env)

        self.assertIn("RIGHT", actions_before)

        # Introducimos el nuevo obstáculo.
        self.assertTrue(
            env.add_obstacle((2, 2))
        )

        actions_after = self.agent.get_valid_actions(env)

        self.assertEqual(
            set(actions_after),
            {"UP", "LEFT"}
        )

    def test_improved_prompt(self):
        """
        Comprueba que el prompt contiene información
        explícita sobre los movimientos accesibles.
        """

        env = create_scenario("S1")

        prompt = self.agent.build_prompt(env)

        self.assertIn(
            "Valid actions from your current position: DOWN, RIGHT.",
            prompt
        )


if __name__ == "__main__":
    unittest.main()