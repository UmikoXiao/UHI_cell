# Urban Fabric Simulation and Generation with Cellular Automata and Genetic Algorithms


## Overview

This repository implements an urban fabric simulation and generation system that combines **Cellular Automata (CA)** and **Genetic Algorithms (GA)** for optimizing urban layouts. The system focuses on minimizing the **Urban Heat Island (UHI)** effect through intelligent urban planning and design.

## Features



* **Cellular Automata Simulation**: Models urban growth and development patterns

* **Genetic Algorithm Optimization**: Evolves optimal urban configurations

* **Urban Heat Island Calculation**: Evaluates thermal performance of urban layouts

* **Parallel Processing**: Utilizes multi-core CPUs for efficient computation

* **Visualization Tools**: Generates visual representations of urban grids and temperature distributions

* **Multiple City Support**: Includes climate data for Beijing, Shanghai, and Guangzhou

## Installation

### Prerequisites



* Python 3.7+

* NumPy

* Matplotlib

* Multiprocessing

* UHI module (not included in this repository)

### Setup



```
\# Clone the repository

git clone https://github.com/yourusername/urban-simulation.git

cd urban-simulation

\# Install dependencies

pip install numpy matplotlib
```

## Usage

### Basic Workflow



1. **Configure Parameters**: Set city-specific parameters in `main.py`

2. **Run Simulation**: Execute the main script to start the optimization process

3. **Analyze Results**: Review generated urban layouts and UHI metrics

### Running the Simulation



```
python main.py
```

### Key Parameters



| Parameter            | Description                             | Default Value |
| -------------------- | --------------------------------------- | ------------- |
| `CITY`               | Target city for simulation              | 'Beijing'     |
| `INITIAL_POPULATION` | Initial number of urban configurations  | 100           |
| `POPULATION`         | Population size for genetic algorithm   | 100           |
| `PRESERVE`           | Number of top performers to preserve    | 10            |
| `XSIZE`, `YSIZE`     | Grid dimensions                         | 40x40         |
| `PLOTRATIO`          | Plot ratio (building height/area ratio) | 4.5           |
| `BUILDINGDENSITY`    | Initial building density                | 0.4           |
| `ITERATION`          | Number of genetic algorithm iterations  | 20            |
| `JITTER`             | Mutation rate                           | 0.2           |

## Code Structure

### `cell.py`

The core module implementing the cellular automata:



* **Network Class**: Represents the urban grid with buildings and open spaces

* **Cellular Automata Rules**: Implements urban evolution rules

* **SVF Calculation**: Computes Sky View Factor for thermal analysis

* **Visualization**: Generates plots of urban layouts and temperature distributions

* **Serialization**: Saves and loads simulation states

### `main.py`

The main controller implementing the genetic algorithm:



* **Genetic Algorithm**: Selection, crossover, and mutation operations

* **UHI Calculation**: Interface to thermal performance evaluation

* **Parallel Processing**: Multi-core computation support

* **Result Tracking**: Records and saves optimization progress

## Example Output

The simulation generates:



* Urban grid visualizations showing building heights and temperature distributions

* Numerical data on UHI intensity across iterations

* Saved simulation states for further analysis

## Contributing



1. Fork the repository

2. Create your feature branch (`git checkout -b feature/amazing-feature`)

3. Commit your changes (`git commit -m 'Add some amazing feature'`)

4. Push to the branch (`git push origin feature/amazing-feature`)

5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments



* Inspired by urban simulation research in computational urban planning

* Built with Python's scientific computing ecosystem

* Utilizes cellular automata principles for urban growth modeling

* Implements genetic algorithms for optimization of complex urban systems

## Contact

For questions or feedback, please contact:

* Project Maintainer: \Umiko