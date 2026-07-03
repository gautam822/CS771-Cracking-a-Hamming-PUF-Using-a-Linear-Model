import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import sys
import os

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# ── Import feature map and hyperparameters from submit.py ────────────
# Make sure submit.py is in the same directory, or adjust the path below
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from submit import my_map, my_params


# ── Data Loading ─────────────────────────────────────────────────────
def load_data(path):
    """Load challenge-response pairs from a text file.
    Each row has 32 challenge bits followed by 1 response bit.
    """
    data = np.loadtxt(path)
    X = data[:, :32].astype(int)   # 32-bit challenges
    y = data[:, 32].astype(int)    # 1-bit responses
    return X, y


# ── Main Experiment ──────────────────────────────────────────────────
def run_main_experiment(X_train_raw, y_train, X_test_map, y_test, seed=42):
    """Run 13 training size trials and collect results."""
    train_sizes = [100, 200, 350, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 7500]
    np.random.seed(seed)
    results = []

    print(f"{'Train Size':>12} | {'Test Acc':>10} | {'Train Acc':>10} | {'Time(s)':>8}")
    print("-" * 52)

    for size in train_sizes:
        idx = np.random.choice(len(X_train_raw), size, replace=False)
        X_sub_raw = X_train_raw[idx]
        y_sub     = y_train[idx]
        X_sub_map = my_map(X_sub_raw)

        params = my_params(X_sub_map, X_sub_raw, y_sub)
        clf = LinearSVC(**params)

        t0 = time.time()
        clf.fit(X_sub_map, y_sub)
        elapsed = time.time() - t0

        train_acc = accuracy_score(y_sub,   clf.predict(X_sub_map))
        test_acc  = accuracy_score(y_test,  clf.predict(X_test_map))
        results.append((size, test_acc, train_acc, elapsed))

        print(f"{size:>12} | {test_acc:>10.4f} | {train_acc:>10.4f} | {elapsed:>8.3f}")

    return np.array(results)


# ── Fine-Grained Threshold Sweep ─────────────────────────────────────
def run_fine_sweep(X_train_raw, y_train, X_test_map, y_test, seed=42):
    """Dense sweep to pinpoint minimum samples for 95/97/99% accuracy."""
    fine_sizes = sorted(set(
        list(range(100, 700,  50)) +
        list(range(700, 2500, 100)) +
        list(range(2500, 5500, 250))
    ))
    np.random.seed(seed)
    fine_acc = {}

    print("\nRunning fine-grained sweep...")
    for sz in fine_sizes:
        idx = np.random.choice(len(X_train_raw), sz, replace=False)
        X_s = my_map(X_train_raw[idx])
        y_s = y_train[idx]
        clf = LinearSVC(**my_params(X_s, X_train_raw[idx], y_s))
        clf.fit(X_s, y_s)
        fine_acc[sz] = accuracy_score(y_test, clf.predict(X_test_map))

    return fine_acc


def find_min_size(threshold, fine_acc):
    """Return the smallest training size that achieves >= threshold accuracy."""
    for sz in sorted(fine_acc):
        if fine_acc[sz] >= threshold:
            return sz, fine_acc[sz]
    return None, None


# ── Plot ─────────────────────────────────────────────────────────────
def make_plot(results, fine_acc, thresholds, save_path='part5_plot.png'):
    """Generate and save the train size vs test accuracy plot."""
    sizes_main = results[:, 0].astype(int)
    test_accs  = results[:, 1]

    fsizes = sorted(fine_acc)
    faccs  = [fine_acc[s] for s in fsizes]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#F9FAFB')

    ax.fill_between(fsizes, faccs, alpha=0.12, color='#2563EB')
    ax.plot(fsizes, faccs, color='#2563EB', lw=2.2, label='Test Accuracy', zorder=4)
    ax.scatter(sizes_main, test_accs, color='#2563EB', s=60, zorder=6,
               edgecolors='white', lw=0.8)

    colors = {'95%': '#EF4444', '97%': '#F59E0B', '99%': '#10B981'}
    for thr, sz, acc, lbl in thresholds:
        col = colors[lbl]
        ax.axhline(thr, color=col, ls='--', lw=1.5, alpha=0.9, label=f'{lbl} threshold')
        ax.axvline(sz,  color=col, ls=':',  lw=1.2, alpha=0.7)
        ax.text(sz + 50, thr + 0.004, f'{sz}', fontsize=8.5,
                color=col, fontweight='bold')

    ax.set_xlabel('Training Set Size', fontsize=12)
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Train Size vs. Test Accuracy — Hamming PUF (Part 5)',
                 fontsize=12.5, fontweight='bold', pad=10)
    ax.legend(fontsize=9, loc='lower right', framealpha=0.9)
    ax.set_ylim(0.75, 1.015)
    ax.set_xlim(0, max(fsizes) + 200)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.grid(True, alpha=0.35, lw=0.7)
    for spine in ax.spines.values():
        spine.set_edgecolor('#E5E7EB')

    fig.tight_layout(pad=1.5)
    fig.savefig(save_path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {save_path}")


# ── Entry Point ──────────────────────────────────────────────────────
if __name__ == '__main__':
    # ---- Paths (adjust if your data files are elsewhere) ----
    TRAIN_PATH = 'public_trn.txt'
    TEST_PATH  = 'public_tst.txt'
    PLOT_PATH  = 'part5_plot.png'

    # ---- Load data ----
    print("Loading data...")
    X_train_raw, y_train = load_data(TRAIN_PATH)
    X_test_raw,  y_test  = load_data(TEST_PATH)
    X_test_map = my_map(X_test_raw)
    print(f"  Train: {X_train_raw.shape}, Test: {X_test_raw.shape}")
    print(f"  Feature map output shape: {X_test_map.shape}\n")

    # ---- Main 13-size experiment ----
    results = run_main_experiment(X_train_raw, y_train, X_test_map, y_test)

    # ---- Fine sweep for thresholds ----
    fine_acc = run_fine_sweep(X_train_raw, y_train, X_test_map, y_test)

    sz95, a95 = find_min_size(0.95, fine_acc)
    sz97, a97 = find_min_size(0.97, fine_acc)
    sz99, a99 = find_min_size(0.99, fine_acc)

    print("\n── Accuracy Milestones ──────────────────────────────")
    print(f"  95% accuracy : {sz95:,} training samples  (achieved {a95*100:.2f}%)")
    print(f"  97% accuracy : {sz97:,} training samples  (achieved {a97*100:.2f}%)")
    print(f"  99% accuracy : {sz99:,} training samples  (achieved {a99*100:.2f}%)")

    # ---- Plot ----
    thresholds = [
        (0.95, sz95, a95, '95%'),
        (0.97, sz97, a97, '97%'),
        (0.99, sz99, a99, '99%'),
    ]
    make_plot(results, fine_acc, thresholds, save_path=PLOT_PATH)

    # ---- Save raw results ----
    np.save('part5_results.npy', results)
    print("Raw results saved to part5_results.npy")
