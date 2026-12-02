"""Run the four RSSI localisation and swarm experiments from the lab.

Dependencies: numpy and matplotlib. Run with --help for input and output paths.
The simulation follows the supplied starter and instructor reference.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P0, D0 = -40.0, 1.0
N_TRUE, SIGMA = 2.7, 3.0
FIELD = 100.0
SRC = np.array([70.0, 60.0])
ANCHORS = np.array([[0, 0], [FIELD, 0], [0, FIELD], [FIELD, FIELD]], dtype=float)
TRIALS, LOCALISATION_SEED = 300, 2
SWARM_SEEDS = range(20)
AGENT_COUNTS = (1, 5, 10, 20)
RADII = (0, 15, 40)
COLORS = ("#216465", "#aa4b27")


def rssi(d, n=N_TRUE, p0=P0, sigma=SIGMA, rng=None):
    """Log-distance RSSI with additive Gaussian shadowing in dB."""
    distance = np.maximum(d, 0.5)
    noise = rng.normal(0, sigma, np.shape(distance)) if rng is not None and sigma > 0 else 0.0
    return p0 - 10 * n * np.log10(distance / D0) + noise


def fit_path_loss(d, r):
    """Return the fitted path-loss exponent, reference RSSI and residual spread."""
    x = 10 * np.log10(d / D0)
    design = np.column_stack([np.ones_like(x), -x])
    (p0, n), *_ = np.linalg.lstsq(design, r, rcond=None)
    residuals = r - (p0 - n * x)
    return float(n), float(p0), float(residuals.std(ddof=2))


def rssi_to_distance(r, n, p0=P0):
    """Invert the log-distance path-loss model."""
    return D0 * np.power(10.0, (p0 - np.asarray(r)) / (10 * n))


def locate(r, n, anchors=ANCHORS, iters=30):
    """Estimate the source position by Gauss–Newton least squares."""
    estimated_distances = rssi_to_distance(r, n)
    position = anchors.mean(axis=0)
    for _ in range(iters):
        offsets = position - anchors
        distances = np.linalg.norm(offsets, axis=1)
        jacobian = offsets / np.maximum(distances[:, None], 1e-6)
        residuals = distances - estimated_distances
        step, *_ = np.linalg.lstsq(jacobian, -residuals, rcond=None)
        position += step
        if np.linalg.norm(step) < 1e-4:
            break
    return np.clip(position, 0, FIELD)


def localisation_error(sigma, n_assumed, trials=TRIALS, seed=LOCALISATION_SEED, K=1):
    """Return mean and median position errors for K readings per anchor."""
    rng = np.random.default_rng(seed)
    distances = np.linalg.norm(ANCHORS - SRC, axis=1)
    repeated_distances = np.broadcast_to(distances, (K, len(ANCHORS)))
    errors = np.empty(trials)
    for trial in range(trials):
        readings = rssi(repeated_distances, sigma=sigma, rng=rng).mean(axis=0)
        errors[trial] = np.linalg.norm(locate(readings, n_assumed) - SRC)
    return float(errors.mean()), float(np.median(errors))


def share_gradients(positions, gradients, radius):
    """Average neighbours' gradients, using one snapshot for all agents."""
    if radius == 0:
        return gradients
    separation = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    neighbours = separation <= radius
    return (neighbours @ gradients) / neighbours.sum(axis=1, keepdims=True)


def run_swarm(
    N, R, steps=150, step_len=2.0, offs=1.0, sigma=6.0, seed=0, momentum=0.7,
    *, return_history=False,
):
    """Return final distances, or positions from iteration 0 through steps."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, FIELD, (N, 2))
    dirs = np.zeros_like(pos)
    sensor_offsets = offs * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    history = [pos] if return_history else None
    for _ in range(steps):
        sensor_positions = pos[:, None, :] + sensor_offsets
        distances = np.linalg.norm(sensor_positions - SRC, axis=2)
        readings = rssi(distances, sigma=sigma, rng=rng)
        gradients = readings[:, ::2] - readings[:, 1::2]
        if R is not None:
            gradients = share_gradients(pos, gradients, R)

        norm = np.linalg.norm(gradients, axis=1, keepdims=True)
        unit = gradients / np.maximum(norm, 1e-9)
        dirs = momentum * dirs + (1 - momentum) * unit
        norm = np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = np.clip(pos + step_len * dirs / np.maximum(norm, 1e-9), 0, FIELD)
        if history is not None:
            history.append(pos)

    if history is not None:
        return np.stack(history)
    return np.linalg.norm(pos - SRC, axis=1)


def swarm_stats(N, R, seeds=len(SWARM_SEEDS), tol=8.0, **kwargs):
    """Return success fraction and median final distance across agents and seeds."""
    distances = np.concatenate([run_swarm(N, R, seed=s, **kwargs) for s in range(seeds)])
    return float((distances < tol).mean()), float(np.median(distances))


def save_figure(fig, output_dir, name):
    fig.savefig(output_dir / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def plot_calibration(d, r, fit, output_dir):
    n, p0, sigma = fit
    x = 10 * np.log10(d / D0)
    line_x = np.linspace(x.min(), x.max(), 200)
    line_y = p0 - n * line_x
    fig, ax = plt.subplots(figsize=(7.2, 3.45), layout="constrained")
    ax.fill_between(line_x, line_y - sigma, line_y + sigma, color=COLORS[0], alpha=0.16,
                    label=r"Fit $\pm$ 1 residual SD")
    ax.scatter(x, r, s=15, color="#607386", alpha=0.67, label="CSV measurements")
    ax.plot(line_x, line_y, color=COLORS[0], linewidth=2, label="OLS fit")
    ax.set(xlabel=r"$10\log_{10}(d/d_0)$", ylabel="RSSI (dBm)")
    ax.legend()
    save_figure(fig, output_dir, "calibration")


def plot_averaging(output_dir):
    sample_counts = np.array([1, 4, 16, 64])
    fig, ax = plt.subplots(figsize=(7.2, 3.25), layout="constrained")
    slopes = {}
    for sigma, color in zip((3, 6), COLORS):
        mean_errors = [
            localisation_error(sigma, N_TRUE, K=k)[0] for k in sample_counts
        ]
        slopes[sigma] = float(np.polyfit(np.log10(sample_counts), np.log10(mean_errors), 1)[0])
        ax.loglog(sample_counts, mean_errors, "o-", color=color, label=f"Noise {sigma} dB")
    ax.set(xlabel="Readings averaged per anchor, K", ylabel="Mean position error (m)")
    ax.set_xticks(sample_counts, labels=[str(k) for k in sample_counts])
    ax.legend()
    save_figure(fig, output_dir, "averaging")
    return slopes


def plot_swarm(single_path, best, output_dir):
    fig, ax = plt.subplots(figsize=(3.8, 3.85), layout="constrained")
    ax.plot(*single_path.T, color=COLORS[0], linewidth=1.2, alpha=0.78, label="Path")
    ax.scatter(*single_path[0], marker="o", color=COLORS[0], s=30, label="Start", zorder=3)
    ax.scatter(*single_path[-1], marker="s", color="#344861", s=30, label="Finish", zorder=4)
    ax.scatter(*SRC, marker="*", color=COLORS[1], s=105, label="Source", zorder=5)
    ax.set(xlabel="x (m)", ylabel="y (m)", xlim=(-2, 102), ylim=(-2, 102), aspect="equal")
    ax.legend(loc="upper left", fontsize=8)
    save_figure(fig, output_dir, "trajectory")

    fig, ax = plt.subplots(figsize=(4.25, 3.85), layout="constrained")
    for (n_agents, radius), color in zip(((1, 0), best), COLORS):
        model = np.stack([
            run_swarm(n_agents, radius, seed=seed, return_history=True) for seed in SWARM_SEEDS
        ])
        means = np.linalg.norm(model - SRC, axis=-1).mean(axis=(0, 2))
        ax.plot(np.arange(means.size), means, color=color, linewidth=2,
                label=f"N = {n_agents}, R = {radius} m")
    ax.set(xlabel="Iteration", ylabel="Mean distance to source (m)")
    ax.legend(fontsize=8)
    save_figure(fig, output_dir, "convergence")


def plot_noise(noise_rows, output_dir):
    noise, fraction, median = np.array(noise_rows).T
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    left.plot(noise, 100 * fraction, "o-", color=COLORS[0])
    left.set(ylabel="Agents finishing within 8 m (%)", ylim=(0, 100))
    right.plot(noise, median, "o-", color=COLORS[1])
    right.set(ylabel="Median final distance (m)", ylim=(0, None))
    for ax in (left, right):
        ax.set(xlabel="RSSI noise SD (dB)", xticks=noise)
    save_figure(fig, output_dir, "noise")


def run_experiments(csv_file, output_dir):
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    d, r = np.loadtxt(csv_file, delimiter=",", skiprows=1, unpack=True)
    order = np.argsort(d)
    nearest, farthest = order[:50], order[-50:]
    fit = fit_path_loss(d, r)
    plot_calibration(d, r, fit, output_dir)

    anchor_rows = {
        sigma: [localisation_error(sigma, n) for n in (2.0, N_TRUE, 3.5)]
        for sigma in (0, 3, 6, 9)
    }
    noiseless_error = anchor_rows[0][1][0]
    if noiseless_error >= 0.1:
        raise RuntimeError(f"Noise-free localisation error exceeds 0.1 m: {noiseless_error:g} m")
    averaging_slopes = plot_averaging(output_dir)

    no_sharing_equal = all(
        np.array_equal(
            run_swarm(n_agents, 0, seed=seed, return_history=True),
            run_swarm(n_agents, None, seed=seed, return_history=True),
        )
        for n_agents in AGENT_COUNTS for seed in SWARM_SEEDS
    )
    if not no_sharing_equal:
        raise RuntimeError("Swarm trajectories differ when sharing is disabled")

    swarm_rows = {
        n_agents: [swarm_stats(n_agents, radius) for radius in RADII]
        for n_agents in AGENT_COUNTS
    }
    best = max(
        ((n_agents, radius) for n_agents in AGENT_COUNTS for radius in RADII),
        key=lambda pair: (
            swarm_rows[pair[0]][RADII.index(pair[1])][0],
            -swarm_rows[pair[0]][RADII.index(pair[1])][1],
        ),
    )
    single_path = run_swarm(1, 0, seed=0, return_history=True)[:, 0]
    plot_swarm(single_path, best, output_dir)

    # Option A hypothesis: stronger RSSI noise reduces success and increases final distance.
    # Fix N and R before sweeping noise, and reuse the same seeds at each level.
    noise_rows = [
        (sigma, *swarm_stats(20, 15, sigma=sigma)) for sigma in (2, 4, 6, 9, 12)
    ]
    plot_noise(noise_rows, output_dir)

    return {
        "fit": fit,
        "near_fit": fit_path_loss(d[nearest], r[nearest]),
        "far_fit": fit_path_loss(d[farthest], r[farthest]),
        "noiseless_error": noiseless_error,
        "anchor_rows": anchor_rows,
        "averaging_slopes": averaging_slopes,
        "swarm_rows": swarm_rows,
        "best": best,
        "single_end": float(np.linalg.norm(single_path[-1] - SRC)),
        "no_sharing_equal": no_sharing_equal,
        "noise_rows": noise_rows,
    }


def main():
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=lab_dir / "calibration_data.csv")
    parser.add_argument("--output-dir", type=Path, default=lab_dir / "lab4_results")
    args = parser.parse_args()
    results = run_experiments(args.calibration, args.output_dir)
    summary = json.dumps(results, indent=2)
    (args.output_dir / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
