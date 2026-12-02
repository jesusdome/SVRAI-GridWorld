"""
Agente de planificación clásica basado en A*.

Este agente utiliza el algoritmo de búsqueda A* para
encontrar un camino óptimo desde su posición actual
hasta el objetivo del entorno GridWorld.
"""

import heapq


class AStarAgent:
    """
    Agente deliberativo que planifica sus acciones
    antes de ejecutarlas en el entorno.

    A* utiliza la función:

        f(n) = g(n) + h(n)

    donde:
        g(n): coste acumulado desde el inicio.
        h(n): coste estimado hasta el objetivo.
        f(n): coste total estimado.
    """

    def heuristic(self, position, goal):
        """
        Calcula la distancia Manhattan entre dos posiciones.

        Esta heurística es adecuada para nuestro GridWorld
        porque solo permite movimientos en cuatro direcciones
        y todos tienen un coste unitario.
        """

        return (
            abs(position[0] - goal[0])
            + abs(position[1] - goal[1])
        )

    def plan(self, env):
        """
        Calcula una secuencia de acciones para alcanzar
        el objetivo desde la posición actual del agente.

        Parámetros:
            env: entorno GridWorld.

        Devuelve:
            Lista ordenada de acciones si existe un camino.
            None si no es posible alcanzar el objetivo.
        """

        # Obtenemos el estado inicial y el objetivo.
        start = env.position
        goal = env.goal

        # Cola de prioridad que almacena las posiciones
        # pendientes de explorar, ordenadas por su valor f(n).
        open_list = []

        # Introducimos la posición inicial en la cola.
        heapq.heappush(
            open_list,
            (self.heuristic(start, goal), start)
        )

        # Diccionario que almacena el menor coste encontrado
        # desde el inicio hasta cada posición.
        g_score = {start: 0}

        # Guarda la posición anterior y la acción utilizada.
        # Permitirá reconstruir el camino al llegar al objetivo.
        came_from = {}

        # Continuamos mientras existan posiciones por explorar.
        while open_list:

            # Extraemos la posición con menor coste estimado.
            _, current = heapq.heappop(open_list)

            # Si alcanzamos el objetivo, reconstruimos el plan.
            if current == goal:
                return self.reconstruct_path(
                    came_from, current
                )

            # Exploramos las cuatro acciones disponibles.
            for action, (dr, dc) in env.ACTIONS.items():

                # Calculamos la posición vecina.
                neighbor = (
                    current[0] + dr,
                    current[1] + dc
                )

                # Descartamos obstáculos y posiciones
                # que se encuentran fuera del tablero.
                if not env.is_valid_position(neighbor):
                    continue

                # Cada movimiento tiene un coste de 1.
                tentative_g = g_score[current] + 1

                # Comprobamos si hemos encontrado un camino
                # mejor hacia la posición vecina.
                if tentative_g < g_score.get(
                    neighbor, float("inf")
                ):

                    # Registramos cómo llegamos a esa posición.
                    came_from[neighbor] = (current, action)

                    # Actualizamos el coste acumulado g(n).
                    g_score[neighbor] = tentative_g

                    # Calculamos la función de evaluación:
                    # f(n) = g(n) + h(n).
                    f_score = (
                        tentative_g
                        + self.heuristic(neighbor, goal)
                    )

                    # Añadimos la posición vecina a la cola
                    # para explorarla posteriormente.
                    heapq.heappush(
                        open_list,
                        (f_score, neighbor)
                    )

        # Si agotamos las posiciones sin alcanzar el objetivo,
        # significa que no existe un camino accesible.
        return None

    def reconstruct_path(self, came_from, current):
        """
        Reconstruye la secuencia de acciones encontrada por A*.

        Recorre las posiciones desde el objetivo hasta el inicio
        utilizando la información almacenada en came_from.
        """

        actions = []

        # Retrocedemos desde el objetivo hasta la posición inicial.
        while current in came_from:

            previous, action = came_from[current]

            actions.append(action)

            current = previous

        # Las acciones se han obtenido en orden inverso.
        # Invertimos la lista para obtener el plan correcto.
        actions.reverse()

        return actions