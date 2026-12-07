"""Render D7's F2 panel D and BC holdback figure from committed validation outputs.

Run from the repository root with the project's Python environment:
    python -B scripts/plot_d7_f2.py --output-dir <empty-directory>

F2 panel D caption
Validation return, unmet energy and Jain index on 450 fixed validation cases.
Masked PPO markers show five-seed means at the 16 logged checkpoints from
20,000 to 300,032 training environment steps. Shading shows pointwise 95%
percentile-bootstrap confidence intervals over seeds, using 10,000 draws and
RNG seed 0. BC (oracle) is shown as a single diamond with a five-seed
confidence interval at zero training environment steps, after supervised fitting.

Supplementary caption
BC (oracle) mean squared action error on held-back whole days, by supervised
fitting epoch. Each line ends at its seed's recorded stopping epoch.
Circles mark the minimum-holdback-MSE checkpoints selected for environment validation.

The published figures use validation artifacts at fafe310. The script reads
only committed main-seed curves, validation summaries and BC fit histories.
"""

from argparse import ArgumentParser
from io import StringIO
from pathlib import Path
import json
import subprocess

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from faircharge.eval import plot_style
from faircharge.eval.stats import bootstrap_ci


SEEDS = range(5)
METRICS = (
    ('val_return', 'Validation return'),
    ('val_unmet_kwh', 'Unmet energy (kWh/day)'),
    ('val_jain', 'Jain index'),
)
MASKED = plot_style.style('masked_ppo')['color']
BC = plot_style.style('bc')['color']


def committed(ref, path):
    return subprocess.check_output(['git', 'show', f'{ref}:{path}']).decode('utf-8')


def read_curves(ref):
    runs = {}
    for algo in ('masked_ppo', 'bc'):
        frames = []
        for seed in SEEDS:
            folder = f'results/runs/{algo}/main/seed{seed}'
            frame = pd.read_csv(StringIO(committed(ref, f'{folder}/curves.csv')))
            assert frame.env_step.is_unique and frame.env_step.is_monotonic_increasing
            assert np.isfinite(frame[[key for key, _ in METRICS]]).all().all()
            summary = json.loads(committed(ref, f'{folder}/val_summary.json'))
            assert summary['n_scenarios'] == 450 and summary['env_steps'] == (0 if algo == 'bc' else 300032)
            frames.append(frame.set_index('env_step'))
        expected = [0] if algo == 'bc' else [*range(20000, 300001, 20000), 300032]
        assert all(frame.index.tolist() == expected for frame in frames)
        runs[algo] = (np.array(expected), frames)
    return runs


def interval(frames, key):
    stack = np.stack([frame[key].to_numpy() for frame in frames])
    stats = np.array([bootstrap_ci(column) for column in stack.T]).T
    assert np.allclose(stats[0], stack.mean(axis=0))
    assert np.isfinite(stats).all() and (stats[1] <= stats[0]).all() and (stats[0] <= stats[2]).all()
    return stats


def format_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color='#E5E5E5', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)

def save(fig, out, stem):
    for suffix in ('png', 'pdf'):
        target = out / f'{stem}.{suffix}'
        fig.savefig(target, dpi=300, facecolor='white')
        assert target.stat().st_size > 1000
        print(target)
    plt.close(fig)


def plot_validation(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True, constrained_layout=True)
    for ax, (metric, label) in zip(axes, METRICS):
        steps, frames = runs['masked_ppo']
        mean, lo, hi = interval(frames, metric)
        x = steps / 1000
        ax.fill_between(x, lo, hi, color=MASKED, alpha=0.2, linewidth=0)
        ax.plot(x, mean, color=MASKED, linewidth=2, zorder=3)
        ax.scatter(x, mean, color=MASKED, s=8, zorder=4)
        mean_bc, lo_bc, hi_bc = interval(runs['bc'][1], metric)[:, 0]
        ax.errorbar([0], [mean_bc], [[mean_bc - lo_bc], [hi_bc - mean_bc]],
                    fmt='D', color=BC, markeredgecolor='#5C355C', markersize=5.5,
                    capsize=4, elinewidth=1.8, capthick=1.4, zorder=5)
        ax.set(xlim=(-12, 312), xticks=range(0, 301, 50),
               xlabel='Training environment steps (thousands)')
        ax.set_title(label, fontsize=10)
        format_axis(ax)
        print(f'{metric} BC @0: {mean_bc:.8f} [{lo_bc:.8f}, {hi_bc:.8f}]')
    handles = [
        Line2D([], [], color=MASKED, linewidth=2, marker='o', markersize=3,
               label=plot_style.label('masked_ppo')),
        Line2D([], [], color=BC, marker='D', linestyle='none', markersize=5.5,
               markeredgecolor='#5C355C', label=plot_style.label('bc')),
    ]
    axes[0].legend(handles=handles, loc='center right', frameon=False, fontsize=8)
    fig.suptitle('D  ·  Safe RL and imitation on validation — mean and 95% bootstrap CI over five seeds',
                 fontsize=11)
    assert all(len(ax.containers) == 1 for ax in axes)
    save(fig, out, 'F2_curves_D')


def plot_holdback(ref, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.6), constrained_layout=True)
    linestyles = ['-', '--', '-.', ':', (0, (5, 2, 1, 2))]
    for seed, linestyle in zip(SEEDS, linestyles):
        fit = json.loads(committed(ref, f'results/runs/bc/main/seed{seed}/bc_fit.json'))
        mse = np.asarray(fit['holdback_mse_by_epoch'], dtype=float)
        best = fit['best_epoch']
        assert len(mse) == fit['epochs'] and best == int(mse.argmin()) + 1
        assert np.isfinite(mse).all() and np.isclose(mse[best-1], fit['holdback']['mse'])
        ax.plot(np.arange(1, len(mse)+1), mse, color=BC,
                linestyle=linestyle, linewidth=1.8, label=f'Seed {seed}')
        ax.scatter(best, mse[best-1], color=BC, edgecolor='#5C355C', zorder=5, s=24)
    ax.set(xlabel='Supervised fitting epoch', ylabel='Holdback MSE (normalized action units²)')
    ax.set_title('BC (oracle) · whole-day holdback loss', loc='left', fontsize=11)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    format_axis(ax)
    seed_handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=seed_handles + [
        Line2D([], [], marker='o', linestyle='none', color=BC, markeredgecolor='#5C355C',
               markersize=4.5, label='Selected epoch')
    ], ncol=2, frameon=False, fontsize=8, loc='upper right')
    save(fig, out, 'bc_holdback_mse')

def main():
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--ref', default='HEAD', help='Git ref for committed validation artifacts')
    parser.add_argument('--output-dir', type=Path, default=Path('results/figures'))
    args = parser.parse_args()
    ref = subprocess.check_output(['git', 'rev-parse', '--verify', f'{args.ref}^{{commit}}'],
                                  text=True).strip()
    stems = ('F2_curves_D', 'bc_holdback_mse')
    targets = [args.output_dir / f'{stem}.{suffix}' for stem in stems for suffix in ('png', 'pdf')]
    if any(path.exists() for path in targets):
        parser.error('an output figure already exists; choose a different --output-dir')

    plt.switch_backend('Agg')
    plt.style.use('default')
    plt.rcParams.update({'pdf.fonttype': 42, 'axes.labelsize': 9, 'font.size': 9})
    plot_style.check_panel(['masked_ppo', 'bc'])
    runs = read_curves(ref)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_validation(runs, args.output_dir)
    plot_holdback(ref, args.output_dir)


if __name__ == '__main__':
    main()
