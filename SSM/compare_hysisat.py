"""Compare a HySI-SAT run with ARHMMs (Dynamax LinearAutoregressiveHMM) fitted on the same dataset.

The ARHMM is the probabilistic version of HySI-SAT's SARX model: for state z(k)
    y(k) = A_z y(k-1) + b_z + noise,   noise ~ N(0, Sigma_z),   z a Markov chain.
Instead of a bound |e| <= delta and a minimum dwell time it has Gaussian noise and a transition matrix;
transition_matrix_stickiness adds prior counts to staying in the same state (fewer, longer segments).
Dynamax has no learnable rSLDS (its slds module only filters with known parameters), so this is the
closest model in the library.

For every number of states K, EM is run from several seeds and the fit with the highest log joint is kept.
The ARHMM states are relabelled to best match the HySI-SAT modes (Hungarian matching on the overlap).

Run from the repo root in the hysisat-new environment:
    python SSM/compare_hysisat.py [--run results/wpow_cal60s] [--name comb3x2_g3_nrem_wpow_cal60s]
                                  [--states 4 6] [--stickiness 0] [--seeds 5] [--em-iters 200]
Saves SSM/<run>_arhmm_compare.png and .txt.
"""
import argparse
import glob
import os

import jax
import jax.random as jr
import matplotlib
import numpy as np
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update("jax_enable_x64", True)
from dynamax.hidden_markov_model import LinearAutoregressiveHMM  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="results/wpow_cal60s", help="HySI-SAT run folder")
p.add_argument("--name", default="comb3x2_g3_nrem_wpow_cal60s", help="dataset in Data/ (<name>_output.txt)")
p.add_argument("--states", type=int, nargs="+", default=[4, 6], help="numbers of ARHMM states")
p.add_argument("--stickiness", type=float, default=0.0, help="prior counts for self-transitions")
p.add_argument("--seeds", type=int, default=5, help="EM restarts per number of states")
p.add_argument("--em-iters", type=int, default=200)
p.add_argument("--fs", type=float, default=20.0, help="sampling rate in Hz")
args = p.parse_args()

# --- data and HySI-SAT result. HySI-SAT drops the first sample (it has no y(k-1)), so does the comparison.
Y = np.loadtxt(f"Data/{args.name}_output.txt", delimiter=",", ndmin=2).T  # samples x outputs
result = sorted(glob.glob(os.path.join(args.run, "Data/IdentifiedDatasets/*/")))[-1]
sigma = sio.loadmat(os.path.join(result, "Sigmat.mat"))["sigmat"].ravel().astype(int)
assert len(sigma) == len(Y) - 1, (len(sigma), len(Y))
T, N = Y.shape
t = np.arange(1, T) / args.fs  # time of the compared samples (s)


def switches(z):
    return t[1:][np.diff(z) != 0]


def one_step_rms(z):
    """RMS one-step error of least-squares models y(k) = A y(k-1) + b fitted per state of z."""
    X = np.hstack([Y[:-1], np.ones((T - 1, 1))])
    E = np.zeros((T - 1, N))
    for k in np.unique(z):
        W = np.linalg.lstsq(X[z == k], Y[1:][z == k], rcond=None)[0]
        E[z == k] = Y[1:][z == k] - X[z == k] @ W
    return np.sqrt((E ** 2).mean())


def match(z, K, ref):
    """New labels for the K states of z: the reference mode they overlap most with (Hungarian matching);
    states left without a partner get the next free labels. Also returns the overlap counts."""
    C = np.array([[np.sum((ref == i) & (z == j)) for j in range(K)] for i in range(ref.max() + 1)])
    rows, cols = linear_sum_assignment(-C)
    labels = np.full(K, -1)
    labels[cols] = rows
    labels[labels < 0] = ref.max() + 1 + np.arange((labels < 0).sum())
    return labels, C


lines = [f"Dataset {args.name}: {N} outputs x {T} samples; compared on samples 1..{T - 1} ({t[-1]:.2f} s)",
         f"HySI-SAT run {args.run}: {sigma.max() + 1} modes, switches at (s): "
         + ", ".join(f"{s:.2f}" for s in switches(sigma)),
         f"ARHMM: 1 lag, stickiness {args.stickiness}, best of {args.seeds} EM restarts x {args.em_iters} iterations",
         "",
         "One-step RMS error of least-squares models per state (same model class for all rows):",
         f"  one model for all samples      {one_step_rms(np.zeros(T - 1, int)):.3f}",
         f"  HySI-SAT modes                 {one_step_rms(sigma):.3f}"]
fits = {}
for K in args.states:
    best = None
    for seed in range(args.seeds):
        model = LinearAutoregressiveHMM(K, N, num_lags=1, transition_matrix_stickiness=args.stickiness)
        inputs = model.compute_inputs(Y)
        params, props = model.initialize(jr.PRNGKey(seed), method="kmeans", emissions=Y)
        params, lls = model.fit_em(params, props, Y, inputs=inputs, num_iters=args.em_iters, verbose=False)
        if best is None or lls[-1] > best[0]:
            best = (float(lls[-1]), seed, model, params, inputs)
    ll, seed, model, params, inputs = best
    z = np.asarray(model.most_likely_states(params, Y, inputs=inputs))[1:]
    labels, C = match(z, K, sigma)
    fits[K] = labels[z]
    lines += [f"  ARHMM K={K} (Viterbi states)     {one_step_rms(z):.3f}"]
    lines_K = [
        "",
        f"ARHMM K={K}: best seed {seed}, log joint {ll:.1f}",
        f"  states used: {len(np.unique(z))}, segments: {(np.diff(z) != 0).sum() + 1}",
        f"  adjusted Rand index with HySI-SAT: {adjusted_rand_score(sigma, z):.3f} (1 = same partition, 0 = chance)",
        "  switches at (s): " + ", ".join(f"{s:.2f}" for s in switches(z)),
        "  overlap in samples (rows: HySI-SAT modes, columns: ARHMM states, relabelled):",
        "        " + "".join(f"{labels[j]:>6}" for j in range(K)),
    ] + [f"    {i:>2}  " + "".join(f"{c:>6}" for c in row) for i, row in enumerate(C)]
    fits[K, "text"] = lines_K
for K in args.states:
    lines += fits.pop((K, "text"))

out = f"SSM/{os.path.basename(os.path.normpath(args.run))}_arhmm_compare"
if args.stickiness:
    out += f"_sticky{args.stickiness:g}"
open(out + ".txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# --- figure: features, HySI-SAT modes and ARHMM states on the same time axis
rows = [("HySI-SAT", sigma)] + [(f"ARHMM K={K}", fits[K]) for K in args.states]
fig, axs = plt.subplots(len(rows) + 1, 1, figsize=(12, 3 + 0.7 * len(rows)), sharex=True,
                        gridspec_kw={"height_ratios": [4] + [0.6] * len(rows)})
axs[0].imshow(Y[1:].T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest",
              extent=[t[0], t[-1], N - 0.5, -0.5])
axs[0].set_ylabel("feature")
axs[0].set_title(f"{args.name}: features, HySI-SAT modes and ARHMM states (matched colours)", loc="left")
for ax, (label, z) in zip(axs[1:], rows):
    ax.imshow(z[None], aspect="auto", cmap="tab10", vmin=0, vmax=9, interpolation="nearest",
              extent=[t[0], t[-1], 0, 1])
    for s in switches(sigma):
        ax.axvline(s, color="k", lw=1, ls="--")
    ax.set_yticks([])
    ax.set_ylabel(label, rotation=0, ha="right", va="center")
axs[-1].set_xlabel("time (s); dashed: HySI-SAT switches")
fig.tight_layout()
fig.savefig(out + ".png", dpi=120)
print(f"saved {out}.txt and {out}.png")
