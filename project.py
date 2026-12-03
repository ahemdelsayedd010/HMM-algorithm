import numpy as np
import pandas as pd


def normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Normalize rows of a 2D array so each row sums to 1."""
    row_sums = mat.sum(axis=1, keepdims=True)
    return np.divide(mat, row_sums, out=np.zeros_like(mat, dtype=float), where=row_sums > 0)


def print_matrix(name: str, mat: np.ndarray, row_labels=None, col_labels=None) -> None:
    """Pretty-print a vector or matrix with row/column labels."""
    print(f"\n{name}:")
    if mat.ndim == 1:
        labels = row_labels if row_labels is not None else [f"S{i}" for i in range(len(mat))]
        df_vec = pd.DataFrame([mat], columns=labels)
        print(df_vec.round(4).to_string(index=False))
    else:
        r_lbl = row_labels if row_labels is not None else [f"S{i}" for i in range(mat.shape[0])]
        c_lbl = col_labels if col_labels is not None else [f"C{j}" for j in range(mat.shape[1])]
        df_mat = pd.DataFrame(mat, index=r_lbl, columns=c_lbl)
        print(df_mat.round(4).to_string())


# ============================================================
# R1: DATASET SELECTION AND PREPROCESSING
# ============================================================
print("=" * 60)
print("R1: DATASET SELECTION AND PREPROCESSING")
print("=" * 60)

df = pd.read_csv("DailyDelhiClimateTrain.csv")

print("\nOriginal Dataset:")
print(df.head())

print("\nDataset Information:")
print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])
print("Columns:", df.columns.tolist())

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Records:", df.duplicated().sum())

if df["meantemp"].isnull().any() or not np.isfinite(df["meantemp"]).all():
    raise ValueError("Invalid or missing temperature values detected!")

temperature = df["meantemp"].to_numpy()

# 0 = Low (< 18°C), 1 = Medium (18°C to < 30°C), 2 = High (>= 30°C)
observations = np.where(
    temperature < 18.0, 0,
    np.where(temperature < 30.0, 1, 2)
)

symbol_names = {0: "Low", 1: "Medium", 2: "High"}
symbols, counts = np.unique(observations, return_counts=True)

print("\nObservation Distribution:")
for symbol, count in zip(symbols, counts):
    percentage = (count / len(observations)) * 100
    print(f"  {symbol_names[symbol]} ({symbol}): {count} observations ({percentage:.2f}%)")

df["observation"] = observations
df["year"] = df["date"].dt.year
df.to_csv("DelhiClimate_Preprocessed.csv", index=False)

# Group complete annual sequences (2013-2015) for training
train_df = df[df["year"].isin([2013, 2014, 2015])]
train_sequences = [
    grp["observation"].to_numpy()
    for _, grp in train_df.groupby("year", sort=True)
]

print(f"\nTraining Sequences: {len(train_sequences)} full years (2013-2015), "
      f"lengths={[len(s) for s in train_sequences]}")


# ============================================================
# R2: HIDDEN MARKOV MODEL DESIGN
# ============================================================
print("\n" + "=" * 60)
print("R2: HIDDEN MARKOV MODEL DESIGN")
print("=" * 60)

N = 3  # Number of hidden states
M = 3  # Number of observation symbols

hidden_states = ["Hidden State 0", "Hidden State 1", "Hidden State 2"]
observation_symbols = ["Low", "Medium", "High"]

expected_meanings = {
    0: "Cold / Winter Regime",
    1: "Moderate / Transition Regime",
    2: "Hot / Summer Regime",
}

print(f"Number of Hidden States (N): {N}")
print(f"Number of Observation Symbols (M): {M}")
for idx, meaning in expected_meanings.items():
    print(f"  State {idx}: expected -> {meaning}")


# ============================================================
# R3: INITIALIZATION
# ============================================================
print("\n" + "=" * 60)
print("R3: INITIALIZATION")
print("=" * 60)


def init_hmm(num_states: int, num_obs: int, seed: int = 42, sticky_diag: float = 0.0):
    """Initialize valid pi, P, and E such that each row/distribution sums to 1."""
    rng = np.random.default_rng(seed)
    pi = rng.dirichlet(np.ones(num_states))
    P = rng.dirichlet(np.ones(num_states), size=num_states)
    if sticky_diag > 0.0:
        P = (1.0 - sticky_diag) * P + sticky_diag * np.eye(num_states)
        P = normalize_rows(P)
    E = rng.dirichlet(np.ones(num_obs), size=num_states)
    return pi, P, E


pi_init, P_init, E_init = init_hmm(N, M, seed=101, sticky_diag=0.6)
assert np.allclose(pi_init.sum(), 1.0)
assert np.allclose(P_init.sum(axis=1), 1.0)
assert np.allclose(E_init.sum(axis=1), 1.0)

print_matrix("Initial pi", pi_init, hidden_states)
print_matrix("Initial P", P_init, hidden_states, hidden_states)
print_matrix("Initial E", E_init, hidden_states, observation_symbols)


# ============================================================
# R4: BAUM-WELCH ALGORITHM
# ============================================================
print("\n" + "=" * 60)
print("R4: BAUM-WELCH ALGORITHM")
print("=" * 60)


def forward_scaled(obs: np.ndarray, pi: np.ndarray, P: np.ndarray, E: np.ndarray):
    """Scaled forward pass to prevent numerical underflow."""
    T = len(obs)
    num_states = len(pi)
    alpha = np.zeros((T, num_states))
    scales = np.zeros(T)

    alpha[0] = pi * E[:, obs[0]]
    scales[0] = alpha[0].sum()
    if scales[0] > 0:
        alpha[0] /= scales[0]

    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ P) * E[:, obs[t]]
        scales[t] = alpha[t].sum()
        if scales[t] > 0:
            alpha[t] /= scales[t]

    log_likelihood = float(np.sum(np.log(np.maximum(scales, 1e-300))))
    return alpha, scales, log_likelihood


def backward_scaled(obs: np.ndarray, P: np.ndarray, E: np.ndarray, scales: np.ndarray):
    """Scaled backward pass aligned with forward scaling factors."""
    T = len(obs)
    num_states = P.shape[0]
    beta = np.zeros((T, num_states))

    beta[-1] = 1.0
    if scales[-1] > 0:
        beta[-1] /= scales[-1]

    for t in range(T - 2, -1, -1):
        beta[t] = P @ (E[:, obs[t + 1]] * beta[t + 1])
        if scales[t] > 0:
            beta[t] /= scales[t]

    return beta


def baum_welch(
    sequences,
    num_states: int,
    num_obs: int,
    pi_init: np.ndarray,
    P_init: np.ndarray,
    E_init: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
):
    """Train HMM parameters (pi, P, E) from observation sequences via Baum-Welch."""
    pi = pi_init.copy()
    P = P_init.copy()
    E = E_init.copy()
    log_likelihood_history = []
    prev_ll = -np.inf

    for _ in range(max_iter):
        pi_num = np.zeros(num_states)
        P_num = np.zeros((num_states, num_states))
        P_den = np.zeros(num_states)
        E_num = np.zeros((num_states, num_obs))
        E_den = np.zeros(num_states)
        total_ll = 0.0

        for obs in sequences:
            T = len(obs)
            if T == 0:
                continue

            alpha, scales, seq_ll = forward_scaled(obs, pi, P, E)
            beta = backward_scaled(obs, P, E, scales)
            total_ll += seq_ll

            # State occupancy gamma[t, i] = P(S_t = i | O, model)
            gamma = alpha * beta
            g_sum = gamma.sum(axis=1, keepdims=True)
            gamma = np.divide(gamma, g_sum, out=np.zeros_like(gamma), where=g_sum > 0)

            pi_num += gamma[0]
            E_den += gamma.sum(axis=0)
            for t in range(T):
                E_num[:, obs[t]] += gamma[t]

            # Pairwise transition occupancy xi_t[i, j] = P(S_t = i, S_{t+1} = j | O, model)
            if T > 1:
                P_den += gamma[:-1].sum(axis=0)
                for t in range(T - 1):
                    xi_t = (alpha[t][:, None] * P) * (E[:, obs[t + 1]] * beta[t + 1])[None, :]
                    xi_sum = xi_t.sum()
                    if xi_sum > 0:
                        P_num += xi_t / xi_sum

        log_likelihood_history.append(total_ll)

        # M-step re-estimation
        pi = pi_num / max(len(sequences), 1)
        pi = pi / pi.sum() if pi.sum() > 0 else np.full(num_states, 1.0 / num_states)

        P = np.divide(P_num, P_den[:, None], out=P.copy(), where=P_den[:, None] > 0)
        P = normalize_rows(P)

        E = np.divide(E_num, E_den[:, None], out=E.copy(), where=E_den[:, None] > 0)
        E = normalize_rows(E)

        if abs(total_ll - prev_ll) < tol:
            break
        prev_ll = total_ll

    return pi, P, E, log_likelihood_history


pi_learned, P_learned, E_learned, ll_history = baum_welch(
    train_sequences, N, M, pi_init, P_init, E_init
)

print(f"Baum-Welch finished in {len(ll_history)} iterations.")
print(f"Final Log-Likelihood: {ll_history[-1]:.4f}")
print_matrix("Estimated pi", pi_learned, hidden_states)
print_matrix("Estimated P", P_learned, hidden_states, hidden_states)
print_matrix("Estimated E", E_learned, hidden_states, observation_symbols)