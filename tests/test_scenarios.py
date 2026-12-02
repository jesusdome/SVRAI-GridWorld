"""
Pruebas de validación de los escenarios experimentales.

Comprueba que los entornos tienen una posición inicial
y un objetivo válidos, que existe un camino inicial
y que las variantes dinámicas parten del mismo tablero
que sus correspondientes variantes estáticas.
"""

import unittest

from scenarios import SCENARIOS, create_scenario
from agents.astar_agent import AStarAgent


class TestScenarios(unittest.TestCase):

    def test_valid_positions(self):
        """
        Comprueba que el inicio y el objetivo son válidos
        en todos los escenarios.
        """

        for scenario_id in SCENARIOS:

            with self.subTest(scenario=scenario_id):

                env = create_scenario(scenario_id)

                self.assertTrue(
                    env.is_valid_position(env.start)
                )

                self.assertTrue(
                    env.is_valid_position(env.goal)
                )

    def test_initial_path_exists(self):
        """
        Comprueba que todos los escenarios tienen
        inicialmente un camino accesible hasta la meta.
        """

        agent = AStarAgent()

        for scenario_id in SCENARIOS:

            with self.subTest(scenario=scenario_id):

                env = create_scenario(scenario_id)

                plan = agent.plan(env)

                self.assertIsNotNone(plan)

    def test_independent_environments(self):
        """
        Comprueba que dos ejecuciones del mismo escenario
        no comparten el estado interno del entorno.
        """

        env1 = create_scenario("S1")
        env2 = create_scenario("S1")

        # Modificamos únicamente el primer entorno.
        env1.move("RIGHT")
        env1.add_obstacle((2, 2))

        # El segundo entorno debe permanecer intacto.
        self.assertEqual(env2.position, env2.start)
        self.assertEqual(env2.steps, 0)
        self.assertNotIn((2, 2), env2.obstacles)

    def test_dynamic_scenarios(self):
        """
        Comprueba que las variantes estáticas y dinámicas
        tienen las mismas condiciones iniciales.
        """

        pairs = [
            ("S2", "D1"),
            ("S3", "D2")
        ]

        for static_id, dynamic_id in pairs:

            with self.subTest(scenario=dynamic_id):

                static_env = create_scenario(static_id)
                dynamic_env = create_scenario(dynamic_id)

                self.assertEqual(
                    static_env.obstacles,
                    dynamic_env.obstacles
                )

                self.assertEqual(
                    static_env.start,
                    dynamic_env.start
                )

                self.assertEqual(
                    static_env.goal,
                    dynamic_env.goal
                )

                self.assertEqual(
                    static_env.rows,
                    dynamic_env.rows
                )

                self.assertEqual(
                    static_env.cols,
                    dynamic_env.cols
                )

                # El nuevo obstáculo debe estar inicialmente
                # en una casilla libre.
                new_obstacle = SCENARIOS[dynamic_id][
                    "new_obstacle"
                ]

                self.assertTrue(
                    dynamic_env.is_valid_position(new_obstacle)
                )

                self.assertNotIn(
                    new_obstacle,
                    [dynamic_env.start, dynamic_env.goal]
                )


if __name__ == "__main__":
    unittest.main()