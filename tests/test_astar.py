"""
Pruebas del agente de planificación clásica A*.

El objetivo de estas pruebas es comprobar que el agente
encuentra caminos óptimos en diferentes escenarios y que
es capaz de detectar situaciones sin solución.

Utilizamos unittest, una librería estándar de Python,
por lo que no necesitamos instalar ninguna dependencia.
"""

import unittest

from gridworld import GridWorld
from agents.astar_agent import AStarAgent


class TestAStarAgent(unittest.TestCase):
    """
    Conjunto de pruebas para validar el funcionamiento
    del agente A* antes de realizar los experimentos.
    """

    def setUp(self):
        """
        Crea un nuevo agente antes de ejecutar cada prueba.

        De esta forma, las pruebas son independientes
        unas de otras.
        """

        self.agent = AStarAgent()

    def check_path(self, env, expected_steps):
        """
        Comprueba que A* encuentra y ejecuta un camino
        válido con el número de movimientos esperado.

        Parámetros:
            env: entorno GridWorld que vamos a utilizar.
            expected_steps: longitud del camino óptimo.
        """

        initial_position = env.position

        # Calculamos el plan mediante A*.
        actions = self.agent.plan(env)

        # Comprobamos que se ha encontrado un camino.
        self.assertIsNotNone(actions)

        # La planificación no debe mover físicamente al agente.
        self.assertEqual(env.position, initial_position)

        # Comprobamos la longitud del camino obtenido.
        self.assertEqual(len(actions), expected_steps)

        # Ejecutamos las acciones y comprobamos que son válidas.
        for action in actions:
            self.assertTrue(env.move(action))

        # El agente debe haber llegado al objetivo.
        self.assertTrue(env.is_goal())

        # Verificamos las métricas finales.
        self.assertEqual(env.steps, expected_steps)
        self.assertEqual(env.invalid_actions, 0)

    def test_empty_grid(self):
        """
        Escenario 1: tablero sin obstáculos.

        El agente debe alcanzar el objetivo realizando
        el menor número posible de movimientos.
        """

        env = GridWorld(
            rows=5,
            cols=5,
            start=(0, 0),
            goal=(4, 4),
            obstacles=[]
        )

        self.check_path(env, expected_steps=8)

    def test_grid_with_obstacles(self):
        """
        Escenario 2: obstáculos que bloquean el camino directo.

        El agente debe encontrar una ruta alternativa
        para rodear los obstáculos.
        """

        env = GridWorld(
            rows=5,
            cols=5,
            start=(0, 0),
            goal=(0, 4),
            obstacles=[
                (0, 2),
                (1, 2)
            ]
        )

        self.check_path(env, expected_steps=8)

    def test_unreachable_goal(self):
        """
        Escenario 3: objetivo inaccesible.

        Una barrera de obstáculos divide completamente
        el tablero e impide llegar al objetivo.
        """

        env = GridWorld(
            rows=5,
            cols=5,
            start=(0, 0),
            goal=(4, 4),
            obstacles=[
                (0, 2),
                (1, 2),
                (2, 2),
                (3, 2),
                (4, 2)
            ]
        )

        actions = self.agent.plan(env)

        # A* debe indicar que no existe ningún camino.
        self.assertIsNone(actions)

        # El agente no debe haberse movido.
        self.assertEqual(env.steps, 0)

    def test_start_is_goal(self):
        """
        Escenario 4: el agente comienza en el objetivo.

        En este caso no necesita realizar ningún movimiento,
        por lo que A* debe devolver una lista vacía.
        """

        env = GridWorld(
            rows=5,
            cols=5,
            start=(2, 2),
            goal=(2, 2),
            obstacles=[]
        )

        self.check_path(env, expected_steps=0)


if __name__ == "__main__":
    unittest.main()