"""
Entorno de simulación GridWorld.

Este archivo define el entorno en el que actuarán los agentes
A* y LLM. Se encarga de gestionar el tablero, los obstáculos,
los movimientos del agente y las métricas de ejecución.
"""


class GridWorld:
    """
    Representa un entorno bidimensional de navegación.

    El agente debe desplazarse desde una posición inicial
    hasta un objetivo, evitando obstáculos y respetando
    los límites del tablero.
    """

    # Acciones disponibles y desplazamiento asociado.
    # Las posiciones se representan como (fila, columna).
    ACTIONS = {
        "UP": (-1, 0),
        "DOWN": (1, 0),
        "LEFT": (0, -1),
        "RIGHT": (0, 1)
    }

    def __init__(self, rows, cols, start, goal, obstacles):
        """
        Inicializa el entorno GridWorld.

        Parámetros:
            rows: número de filas del tablero.
            cols: número de columnas del tablero.
            start: posición inicial del agente.
            goal: posición objetivo.
            obstacles: posiciones ocupadas por obstáculos.
        """

        # Características del entorno.
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal

        # Guardamos los obstáculos originales para poder
        # restaurar el escenario al reiniciar una simulación.
        self.initial_obstacles = set(obstacles)

        # Obstáculos presentes actualmente en el entorno.
        # Esta colección podrá modificarse durante la ejecución.
        self.obstacles = self.initial_obstacles.copy()

        # Estado inicial del agente.
        self.position = start

        # Métricas para la comparación experimental.
        self.steps = 0
        self.invalid_actions = 0

    def is_valid_position(self, position):
        """
        Comprueba si una posición es accesible.

        Una posición es válida si está dentro del tablero
        y no está ocupada por ningún obstáculo.
        """

        row, col = position

        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and position not in self.obstacles
        )

    def move(self, action):
        """
        Intenta ejecutar una acción en el entorno.

        Si la acción es válida, actualiza la posición del
        agente y devuelve True.

        Si es inválida, mantiene la posición actual,
        registra el error y devuelve False.
        """

        # Comprobamos si la acción existe.
        if action not in self.ACTIONS:
            self.invalid_actions += 1
            return False

        # Obtenemos la posición actual y el desplazamiento.
        row, col = self.position
        dr, dc = self.ACTIONS[action]

        # Calculamos la posición a la que queremos llegar.
        new_position = (row + dr, col + dc)

        # Comprobamos los límites y los obstáculos.
        if not self.is_valid_position(new_position):
            self.invalid_actions += 1
            return False

        # Ejecutamos el movimiento y registramos el paso.
        self.position = new_position
        self.steps += 1

        return True

    def is_goal(self):
        """
        Comprueba si el agente ha alcanzado el objetivo.
        """

        return self.position == self.goal

    def reset(self):
        """
        Restaura las condiciones iniciales del entorno.

        Reinicia la posición, las métricas y los obstáculos,
        eliminando los cambios producidos durante la simulación.
        """

        self.position = self.start
        self.steps = 0
        self.invalid_actions = 0

        # Restauramos los obstáculos originales.
        self.obstacles = self.initial_obstacles.copy()

    def render(self):
        """
        Muestra el estado actual del tablero por consola.

        A: agente.
        G: objetivo.
        #: obstáculo.
        .: casilla libre.
        """

        # Recorremos todas las posiciones del tablero.
        for row in range(self.rows):
            for col in range(self.cols):

                position = (row, col)

                if position == self.position:
                    symbol = "A"

                elif position == self.goal:
                    symbol = "G"

                elif position in self.obstacles:
                    symbol = "#"

                else:
                    symbol = "."

                print(symbol, end=" ")

            # Salto de línea al terminar cada fila.
            print()




    def add_obstacle(self, position):
        """
        Introduce un nuevo obstáculo durante la simulación.

        Permite representar cambios inesperados en el entorno
        que pueden obligar al agente a modificar su planificación.

        El obstáculo no puede aparecer sobre el agente,
        sobre el objetivo ni en una posición inaccesible.

        Devuelve True si se añade correctamente y False
        en caso contrario.
        """

        # Comprobamos que la posición esté dentro del tablero
        # y que no exista ya un obstáculo en ella.
        if not self.is_valid_position(position):
            return False

        # Evitamos bloquear la posición actual del agente
        # o impedir artificialmente el acceso al objetivo.
        if position == self.position or position == self.goal:
            return False

        # Incorporamos el nuevo obstáculo al entorno.
        self.obstacles.add(position)

        return True

    