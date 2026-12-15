
# Planificación clásica y agentes LLM en GridWorld

**Autor:** Jesús Domenech Galiano  
**Asignatura:** Síntesis, Verificación y Razonamiento sobre Agentes Inteligentes (SVRAI)  
**Máster:** MULCIA - Universidad de Sevilla  
**Curso:** 2026/2027

## Descripción

Este trabajo compara la planificación clásica mediante A* con la selección de acciones basada en modelos de lenguaje (LLM) en un entorno GridWorld con obstáculos estáticos y dinámicos.

Se estudian tres agentes:

- **A\*:** planificación clásica mediante búsqueda y distancia Manhattan.
- **LLM Baseline:** selección de acciones mediante Qwen2.5:3b y memoria de observaciones recientes.
- **LLM Improved:** variante del agente anterior que recibe explícitamente las acciones válidas desde su posición actual.

La evaluación consta de 95 simulaciones: 75 experimentos iniciales distribuidos entre cinco escenarios, tres agentes y cinco repeticiones por combinación, y 20 experimentos complementarios destinados a estudiar la dependencia del prompt y del modelo utilizado.

## Estructura del proyecto

```text
SVRAI_Entrega/
├── agents/                   # Implementación de los agentes
├── tests/                    # Pruebas unitarias
├── results/                  # Resultados experimentales
│   ├── analysis/             # Estadísticas y figuras
│   ├── final_astar.csv
│   ├── final_llm.csv
│   └── final_llm_improved.csv
├── gridworld.py              # Entorno de simulación
├── scenarios.py              # Escenarios experimentales
├── compare_agents.py         # Comparación estática
├── compare_dynamic_agents.py # Simulador común
├── run_experiments.py        # Evaluación experimental
├── analyze_results.py        # Análisis estadístico
├── visualize_trajectories.py # Visualización de trayectorias
├── requirements.txt          # Dependencias
├── Memoria_SVRAI.pdf          # Informe del trabajo
└── README.md
```

## Instalación

Se ha utilizado Python 3.13 durante el desarrollo.


Crear un entorno virtual:

```powershell
python -m venv .venv
```

Activar el entorno virtual en Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Si PowerShell impide la activación debido a su política de ejecución de scripts, ejecutar:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

Este comando modifica la política de ejecución únicamente durante la sesión actual de PowerShell, sin realizar cambios permanentes en el sistema.

A continuación, volver a activar el entorno virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instalar las dependencias del proyecto:

```powershell
python -m pip install -r requirements.txt
```


Para ejecutar los agentes LLM es necesario instalar [Ollama](https://ollama.com/download) y descargar el modelo:

```powershell
ollama pull qwen2.5:3b
```

Ollama debe estar en funcionamiento durante las simulaciones de los agentes LLM.

No es necesario utilizar Ollama para ejecutar las pruebas unitarias, el agente A* o analizar los resultados almacenados.

## Escenarios experimentales

| Escenario | Descripción |
|---|---|
| S1 | Navegación sin obstáculos |
| S2 | Navegación con obstáculos |
| S3 | Navegación con desvío obligatorio |
| D1 | Navegación con un obstáculo dinámico |
| D2 | Desvío obligatorio con un obstáculo dinámico |

Todos los escenarios utilizan tableros de 5 × 5 casillas.

## Reproducción de los experimentos

La configuración definitiva utiliza cinco repeticiones por agente y escenario, un máximo de 30 intentos, temperatura 0 y memoria de diez observaciones recientes.

Para realizar una nueva evaluación:

```powershell
python run_experiments.py --agents astar --repetitions 5 --output results/new_astar.csv

python run_experiments.py --agents llm --repetitions 5 --output results/new_llm.csv

python run_experiments.py --agents llm_improved --repetitions 5 --output results/new_llm_improved.csv
```

Los archivos de salida no deben existir previamente.

Las respuestas de los agentes LLM pueden variar entre ejecuciones, incluso manteniendo la misma configuración.

## Análisis de resultados

Para reproducir el análisis de los resultados originales incluidos en el repositorio:

```powershell
python analyze_results.py
python visualize_trajectories.py
```

Las estadísticas y figuras se guardan en `results/analysis/`.

Ambos programas utilizan los tres archivos `final_*.csv`. Para analizar nuevas ejecuciones deben adaptarse los nombres de los archivos de entrada.

## Experimentos complementarios

Se realizaron 20 simulaciones adicionales para estudiar la dependencia
del comportamiento del agente respecto al prompt y al modelo utilizado.

Se mantienen los escenarios S3 y D1, cinco repeticiones por escenario,
30 intentos, temperatura 0 y memoria de diez observaciones recientes.

### Dependencia del prompt

Se utiliza Qwen2.5:3b con dos ejemplos resueltos incorporados al prompt
original (few-shot prompting).

```powershell
python run_experiments.py --agents llm --prompt-mode few-shot --scenarios S3 D1 --repetitions 5 --output results/new_fewshot.csv
```

### Dependencia del modelo

Se utiliza Qwen2.5:7b manteniendo el prompt Baseline original.

Descargar el modelo:

```powershell
ollama pull qwen2.5:7b
```

Ejecutar los experimentos:

```powershell
python run_experiments.py --agents llm --model qwen2.5:7b --prompt-mode baseline --scenarios S3 D1 --repetitions 5 --output results/new_model_7b.csv
```

Los resultados originales de estos experimentos están disponibles en:

- `results/extra_fewshot.csv`
- `results/extra_model_7b.csv`

Estos experimentos son independientes de las 75 simulaciones originales.
Ninguna de las configuraciones adicionales alcanza la meta en los
escenarios evaluados, aunque se observan diferencias en los patrones
de error, las revisitas y los tiempos de ejecución.

## Resultados principales

| Métrica | A* | LLM Baseline | LLM Improved |
|---|---:|---:|---:|
| Simulaciones | 25 | 25 | 25 |
| Tasa de éxito | 100 % | 40 % | 8 % |
| Acciones inválidas | 0 % | 38,50 % | 13,06 % |
| Media de revisitas | 0 | 5,60 | 16,96 |
| Recuperación dinámica | 100 % | 0 % | 0 % |

La variante LLM Improved reduce las acciones inválidas, pero presenta una menor tasa de éxito y una mayor frecuencia de revisitas.

Los resultados muestran que identificar movimientos válidos no garantiza una planificación global eficaz en los escenarios estudiados.

## Pruebas unitarias

```powershell
python -m unittest discover -s tests -v
```

Las pruebas comprueban el funcionamiento de A*, la configuración de los escenarios y el cálculo de las acciones válidas del agente LLM Improved.

## Memoria

El informe completo del trabajo, incluyendo los fundamentos teóricos, la implementación, la metodología, los resultados y las conclusiones, está disponible en:

[Memoria del trabajo (PDF)](Memoria_SVRAI.pdf)
