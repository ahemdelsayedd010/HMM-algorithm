# Hidden Markov Model for Daily Delhi Climate

## Overview

This project implements a discrete Hidden Markov Model (HMM) for analyzing
daily mean-temperature observations from Delhi. The continuous temperature
values are converted into three observation symbols:

- `Low`: temperature below 18 degrees Celsius
- `Medium`: temperature from 18 to below 30 degrees Celsius
- `High`: temperature at least 30 degrees Celsius

The Baum-Welch algorithm is implemented from scratch using NumPy and pandas.
The implementation uses scaled forward and backward passes to reduce the risk
of numerical underflow.

## Dataset

The input file is `DailyDelhiClimateTrain.csv`. It contains 1,462 observations
with the following columns:

- `date`
- `meantemp`
- `humidity`
- `wind_speed`
- `meanpressure`

This project uses `meantemp` as the observed variable. The script sorts the
records by date and creates the preprocessed output file
`DelhiClimate_Preprocessed.csv`.

## Project Tasks

### R1: Dataset Selection and Preprocessing

- Loads and sorts the daily climate records.
- Checks for missing values and duplicate records.
- Validates `meantemp` values.
- Converts temperatures into Low, Medium, and High symbols.
- Groups the data into three complete yearly training sequences.

### R2: Hidden Markov Model Design

The model uses:

- `N = 3` hidden states
- `M = 3` observation symbols

The intended hidden-state meanings are:

1. Cold or winter regime
2. Moderate or transition regime
3. Hot or summer regime

### R3: Initialization

The initial probability vector and the transition and emission matrices are
normalized so that all probability distributions sum to one. The transition
matrix has a sticky-diagonal initialization.

### R4: Baum-Welch Training

The training process includes:

- Scaled forward pass
- Scaled backward pass
- Gamma state occupancies
- Xi transition occupancies
- Baum-Welch parameter re-estimation

## Requirements

- Python 3
- NumPy
- pandas

Install the dependencies:

```powershell
pip install numpy pandas
```

## How to Run

Open a terminal in the project directory and run:

```powershell
cd "C:\Users\xafro\OneDrive - Alexandria University\Stochastic\HMM-algorithm"
python project.py
```

In VS Code, open `project.py` and click **Run Python File** or press
**Ctrl+F5**. The console output appears in the VS Code Terminal panel.

## Observed Output

The training data contains:

| Observation | Count | Percentage |
|---|---:|---:|
| Low | 315 | 21.55% |
| Medium | 605 | 41.38% |
| High | 542 | 37.07% |

Training uses the 2013, 2014, and 2015 sequences, with 365 observations in
each sequence.

The Baum-Welch algorithm converges after 38 iterations and reaches a final
log-likelihood of `-462.8646`.

### Learned Initial State Distribution

| Hidden State 0 | Hidden State 1 | Hidden State 2 |
|---:|---:|---:|
| 1.0000 | 0.0000 | 0.0000 |

### Learned Transition Matrix

| State | Hidden State 0 | Hidden State 1 | Hidden State 2 |
|---|---:|---:|---:|
| Hidden State 0 | 0.9568 | 0.0000 | 0.0432 |
| Hidden State 1 | 0.0000 | 0.9666 | 0.0334 |
| Hidden State 2 | 0.0276 | 0.0345 | 0.9378 |

### Learned Emission Matrix

| State | Low | Medium | High |
|---|---:|---:|---:|
| Hidden State 0 | 0.9575 | 0.0425 | 0.0000 |
| Hidden State 1 | 0.0000 | 0.1353 | 0.8647 |
| Hidden State 2 | 0.0144 | 0.9659 | 0.0197 |

## Interpretation

The learned emission matrix associates:

- Hidden State 0 mainly with Low temperatures.
- Hidden State 1 mainly with High temperatures.
- Hidden State 2 mainly with Medium temperatures.

The high diagonal values in the transition matrix indicate that the model
assigns a high probability to remaining in the same hidden state between
consecutive observations.

## Project Files

- `project.py`: preprocessing and HMM implementation
- `DailyDelhiClimateTrain.csv`: original climate dataset
- `DelhiClimate_Preprocessed.csv`: generated preprocessed dataset
- `README.md`: project documentation