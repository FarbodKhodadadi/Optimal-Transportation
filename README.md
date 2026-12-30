# Optimal Transportation — Operations Research Project 1

A linear-programming study of the transportation problem for the University of Tehran Operations Research course. The project covers the mathematical model and its properties, duality, revised simplex, the Modified Distribution Method (MODI), and computational experiments.

## Contents

```text
Project1.pdf                 # Project specification
report.pdf                   # Written report
requirements.txt             # Python dependencies
src/
  01_part_c_analytical_solution.ipynb
  02_part_d_optimization_algorithms.ipynb
  03_part_e_computational_investigation.ipynb
  transport_algorithms.py    # Solver-free revised simplex and MODI
figures and results/         # Benchmark CSV files
```

## Setup and execution

```bash
git clone https://github.com/FarbodKhodadadi/Optimal-Transportation.git
cd Optimal-Transportation
python -m venv .venv
```

Activate the virtual environment and install the dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start Jupyter from `src/` so the notebooks can import the Python implementation:

```bash
cd src
jupyter lab
```

Run the notebooks in order: **Part C** (analytical solution and sensitivity), **Part D** (revised simplex and MODI), and **Part E** (reference-solver validation and computational experiments).

