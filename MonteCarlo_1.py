"""
MonteCarlo_1 — Loto 7/39 MC analiza: optimizacija, numericka integracija
i distribucija verovatnoce.

  - ucitava istorijska izvlacenja iz loto7_4624_k43.csv
  - radi Monte Carlo uniformnu referencu za Loto 7/39
  - meri frekvencije brojeva, sumu kombinacije, odd/high/consecutive osobine
  - MC optimizacijom bira top kandidatske kombinacije po empirijskom skoru
  - snima TXT i PNG
"""

import csv
import math
import os
import time
from collections import Counter
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np


T0 = time.time()

CSV_DRAWS = "/Users/4c/Desktop/GHQ/data/loto7_4624_k43.csv"

HERE = os.path.dirname(os.path.abspath(__file__))
TXT_PATH = os.path.join(HERE, "MonteCarlo_1.txt")
PNG_PATH = os.path.join(HERE, "MonteCarlo_1.png")

N_MAX = 39
K_PICK = 7
TOTAL_COMBOS = math.comb(N_MAX, K_PICK)

MC_RUNS = 100_000
MC_SEED = 20260530
TOP_KEEP = 20


def read_loto_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < K_PICK:
                continue
            try:
                nums = tuple(sorted(int(x) for x in row[:K_PICK]))
            except ValueError:
                continue
            if (
                len(nums) == K_PICK
                and len(set(nums)) == K_PICK
                and all(1 <= x <= N_MAX for x in nums)
            ):
                rows.append(nums)
    return rows


def random_combos(rng, n_rows):
    combos = np.empty((n_rows, K_PICK), dtype=np.int16)
    base = np.arange(1, N_MAX + 1)
    for i in range(n_rows):
        combos[i] = np.sort(rng.choice(base, size=K_PICK, replace=False))
    return combos


def combo_features(combos):
    combos = np.asarray(combos, dtype=int)
    sums = combos.sum(axis=1)
    odd_counts = (combos % 2 == 1).sum(axis=1)
    high_counts = (combos >= 20).sum(axis=1)
    consecutive_pairs = (np.diff(combos, axis=1) == 1).sum(axis=1)
    return sums, odd_counts, high_counts, consecutive_pairs


def number_counts(combos):
    counts = np.zeros(N_MAX + 1, dtype=int)
    for row in combos:
        for n in row:
            counts[int(n)] += 1
    return counts


def quantile_distance(value, q25, q50, q75):
    if value < q25:
        return (q25 - value) / max(1.0, q50 - q25)
    if value > q75:
        return (value - q75) / max(1.0, q75 - q50)
    return 0.0


def score_candidates(candidates, hist_counts, hist_stats):
    sums, odds, highs, consec = combo_features(candidates)

    freq_weight = hist_counts[1:] / hist_counts[1:].sum()
    hot_score = np.array([freq_weight[row - 1].sum() for row in candidates])

    sum_q25, sum_q50, sum_q75 = hist_stats["sum_q"]
    odd_mean = hist_stats["odd_mean"]
    high_mean = hist_stats["high_mean"]
    consec_mean = hist_stats["consec_mean"]

    sum_penalty = np.array([quantile_distance(x, sum_q25, sum_q50, sum_q75) for x in sums])
    odd_penalty = np.abs(odds - odd_mean) / 3.0
    high_penalty = np.abs(highs - high_mean) / 3.0
    consec_penalty = np.abs(consec - consec_mean) / 3.0

    return (
        1000.0 * hot_score
        - 1.25 * sum_penalty
        - 0.60 * odd_penalty
        - 0.60 * high_penalty
        - 0.35 * consec_penalty
    )


draws = read_loto_csv(CSV_DRAWS)
hist = np.asarray(draws, dtype=int)
N = len(hist)

rng = np.random.default_rng(MC_SEED)
mc = random_combos(rng, MC_RUNS)

hist_counts = number_counts(hist)
mc_counts = number_counts(mc)

hist_sum, hist_odd, hist_high, hist_consec = combo_features(hist)
mc_sum, mc_odd, mc_high, mc_consec = combo_features(mc)

expected_count = N * K_PICK / N_MAX
p_number = K_PICK / N_MAX
count_std = math.sqrt(N * p_number * (1.0 - p_number))
z_scores = (hist_counts[1:] - expected_count) / count_std

hist_stats = {
    "sum_q": np.quantile(hist_sum, [0.25, 0.50, 0.75]),
    "odd_mean": float(hist_odd.mean()),
    "high_mean": float(hist_high.mean()),
    "consec_mean": float(hist_consec.mean()),
}

mc_scores = score_candidates(mc, hist_counts, hist_stats)
top_idx = np.argsort(mc_scores)[-TOP_KEEP:][::-1]
top_rows = []
seen = set()
for idx in top_idx:
    combo = tuple(int(x) for x in mc[idx])
    if combo in seen:
        continue
    seen.add(combo)
    top_rows.append((combo, float(mc_scores[idx])))

hot_rows = sorted(
    [(n, int(hist_counts[n]), float(z_scores[n - 1])) for n in range(1, N_MAX + 1)],
    key=lambda row: (-row[2], -row[0]),
)
cold_rows = sorted(
    [(n, int(hist_counts[n]), float(z_scores[n - 1])) for n in range(1, N_MAX + 1)],
    key=lambda row: (row[2], -row[0]),
)

sum_q25, sum_q50, sum_q75 = hist_stats["sum_q"]
prob_sum_iqr = float(np.mean((mc_sum >= sum_q25) & (mc_sum <= sum_q75)))
prob_odd_near = float(np.mean(np.abs(mc_odd - round(hist_stats["odd_mean"])) <= 1))
prob_high_near = float(np.mean(np.abs(mc_high - round(hist_stats["high_mean"])) <= 1))
prob_consec_near = float(np.mean(np.abs(mc_consec - round(hist_stats["consec_mean"])) <= 1))

lines = []
lines.append("MonteCarlo_1 — Loto 7/39 MC analiza")
lines.append("=" * 60)
lines.append("")
lines.append(f"CSV:                  {CSV_DRAWS}")
lines.append(f"Ucitano izvlacenja:    {N}")
lines.append(f"C(39,7):              {TOTAL_COMBOS:,}")
lines.append(f"MC_RUNS:              {MC_RUNS:,}")
lines.append(f"MC_SEED:              {MC_SEED}")
lines.append("")
lines.append("Numericka integracija / MC procena verovatnoca:")
lines.append(f"  P(sum u istorijskom IQR [{sum_q25:.0f}, {sum_q75:.0f}]) = {prob_sum_iqr:.6f}")
lines.append(f"  P(odd_count blizu istorijskog proseka)                  = {prob_odd_near:.6f}")
lines.append(f"  P(high_count blizu istorijskog proseka)                 = {prob_high_near:.6f}")
lines.append(f"  P(consecutive_count blizu istorijskog proseka)          = {prob_consec_near:.6f}")
lines.append("")
lines.append("Istorijske statistike:")
lines.append(f"  sum:    mean={hist_sum.mean():.2f}  q25={sum_q25:.0f}  median={sum_q50:.0f}  q75={sum_q75:.0f}")
lines.append(f"  odd:    mean={hist_odd.mean():.4f}")
lines.append(f"  high:   mean={hist_high.mean():.4f}  (brojevi >= 20)")
lines.append(f"  consec: mean={hist_consec.mean():.4f}")
lines.append("")
lines.append("Top 10 toplih brojeva po z-score:")
lines.append(f"  {'broj':>6}{'count':>10}{'z':>12}")
for n, cnt, z in hot_rows[:10]:
    lines.append(f"  {n:>6}{cnt:>10}{z:>12.4f}")
lines.append("")
lines.append("Top 10 hladnih brojeva po z-score:")
lines.append(f"  {'broj':>6}{'count':>10}{'z':>12}")
for n, cnt, z in cold_rows[:10]:
    lines.append(f"  {n:>6}{cnt:>10}{z:>12.4f}")
lines.append("")
lines.append(f"Monte Carlo optimizacija — top {len(top_rows)} kandidata:")
lines.append(f"  {'rank':>4}  {'kombinacija':<32}{'score':>12}")
for rank, (combo, score) in enumerate(top_rows, start=1):
    lines.append(f"  {rank:>4}  {str(combo):<32}{score:>12.6f}")
lines.append("")

elapsed = time.time() - T0
lines.append(f"Ukupno vreme: {timedelta(seconds=int(elapsed))} ({elapsed:.1f} s)")

text = "\n".join(lines) + "\n"
print(text)

with open(TXT_PATH, "w", encoding="utf-8") as f:
    f.write(text)


fig, ax = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("MonteCarlo_1 — Loto 7/39 MC referenca i optimizacija",
             fontsize=14, fontweight="bold")

nums = np.arange(1, N_MAX + 1)
ax[0, 0].bar(nums, hist_counts[1:], color="steelblue", alpha=0.85, label="istorija")
ax[0, 0].axhline(expected_count, color="crimson", linestyle="--",
                label=f"uniformno ocekivanje={expected_count:.1f}")
ax[0, 0].set_title("Frekvencija brojeva u istoriji")
ax[0, 0].set_xlabel("broj")
ax[0, 0].set_ylabel("count")
ax[0, 0].legend(fontsize=8)
ax[0, 0].grid(True, alpha=0.2, axis="y")

colors = ["crimson" if z > 0 else "slategray" for z in z_scores]
ax[0, 1].bar(nums, z_scores, color=colors, alpha=0.85)
ax[0, 1].axhline(0, color="black", linewidth=0.8)
ax[0, 1].axhline(2, color="crimson", linestyle="--", linewidth=1)
ax[0, 1].axhline(-2, color="crimson", linestyle="--", linewidth=1)
ax[0, 1].set_title("Hot/cold z-score prema uniformnoj referenci")
ax[0, 1].set_xlabel("broj")
ax[0, 1].set_ylabel("z-score")
ax[0, 1].grid(True, alpha=0.2, axis="y")

bins_sum = np.arange(28, 252, 6)
ax[1, 0].hist(mc_sum, bins=bins_sum, density=True, color="lightgray",
              edgecolor="white", label="MC uniform")
ax[1, 0].hist(hist_sum, bins=bins_sum, density=True, color="darkorange",
              alpha=0.55, edgecolor="white", label="istorija")
ax[1, 0].axvline(sum_q25, color="black", linestyle="--", linewidth=1)
ax[1, 0].axvline(sum_q75, color="black", linestyle="--", linewidth=1)
ax[1, 0].set_title("Distribucija sume kombinacije")
ax[1, 0].set_xlabel("sum")
ax[1, 0].set_ylabel("density")
ax[1, 0].legend(fontsize=8)
ax[1, 0].grid(True, alpha=0.2)

top_show = top_rows[:10]
labels = ["-".join(str(x) for x in combo) for combo, _ in top_show]
scores = [score for _, score in top_show]
ax[1, 1].barh(np.arange(len(scores)), scores, color="seagreen", alpha=0.85)
ax[1, 1].set_yticks(np.arange(len(scores)))
ax[1, 1].set_yticklabels(labels, fontsize=8)
ax[1, 1].invert_yaxis()
ax[1, 1].set_title("Top MC kandidati po empirijskom skoru")
ax[1, 1].set_xlabel("score")
ax[1, 1].grid(True, alpha=0.2, axis="x")

for a in ax.ravel():
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)

fig.tight_layout()
plt.show()
fig.savefig(PNG_PATH, dpi=160, bbox_inches="tight")

print(f"TXT saved -> {TXT_PATH}")
print(f"PNG saved -> {PNG_PATH}")
print()

"""
MonteCarlo_1 — Loto 7/39 MC analiza
============================================================

CSV:                  /Users/4c/Desktop/GHQ/data/loto7_4624_k43.csv
Ucitano izvlacenja:    4624
C(39,7):              15,380,937
MC_RUNS:              100,000
MC_SEED:              20260530

Numericka integracija / MC procena verovatnoca:
  P(sum u istorijskom IQR [121, 160]) = 0.526010
  P(odd_count blizu istorijskog proseka)                  = 0.767260
  P(high_count blizu istorijskog proseka)                 = 0.764850
  P(consecutive_count blizu istorijskog proseka)          = 0.940950

Istorijske statistike:
  sum:    mean=140.51  q25=121  median=141  q75=160
  odd:    mean=3.5926
  high:   mean=3.6157  (brojevi >= 20)
  consec: mean=1.0692

Top 10 toplih brojeva po z-score:
    broj     count           z
       8       909      3.0293
      23       903      2.7994
      34       871      1.5731
      26       868      1.4581
      37       859      1.1133
      11       858      1.0749
      32       856      0.9983
      33       854      0.9217
      22       850      0.7684
      39       849      0.7301

Top 10 hladnih brojeva po z-score:
    broj     count           z
      17       763     -2.5655
      20       767     -2.4122
      36       785     -1.7225
      30       786     -1.6841
       1       786     -1.6841
      27       788     -1.6075
      15       796     -1.3009
      14       808     -0.8411
      12       810     -0.7644
       4       811     -0.7261

Monte Carlo optimizacija — top 20 kandidata:
  rank  kombinacija                            score
     1  (8, 11, 23, 26, 29, 33, 34)       188.137104
     2  (8, 11, 21, 22, 23, 26, 34)       187.490351
     3  (8, 9, 11, 23, 25, 26, 32)        187.387533
     4  (8, 11, 23, 26, 28, 33, 34)       187.300817
     5  (5, 8, 11, 23, 34, 37, 39)        187.264069
     6  (8, 10, 11, 22, 23, 34, 38)       187.243193
     7  (5, 8, 9, 11, 23, 32, 34)         187.225509
     8  (2, 8, 9, 11, 23, 34, 37)         187.132825
     9  (6, 7, 8, 23, 26, 34, 37)         187.072456
    10  (8, 10, 22, 23, 29, 32, 37)       186.999870
    11  (2, 8, 23, 26, 29, 32, 34)        186.996151
    12  (5, 8, 11, 23, 26, 35, 37)        186.986017
    13  (6, 8, 23, 26, 29, 33, 34)        186.972975
    14  (2, 8, 11, 23, 25, 26, 37)        186.962842
    15  (8, 9, 10, 23, 32, 34, 38)        186.934246
    16  (7, 8, 23, 24, 32, 33, 34)        186.882281
    17  (3, 8, 16, 23, 32, 34, 37)        186.840046
    18  (8, 10, 11, 23, 24, 35, 37)       186.831428
    19  (7, 8, 9, 23, 29, 34, 38)         186.831428
    20  (7, 8, 10, 23, 25, 32, 37)        186.777474

Ukupno vreme: 0:00:00 (0.9 s)

TXT saved -> /Users/4c/Desktop/GHQ/MonteCarlo/MonteCarlo_1.txt
PNG saved -> /Users/4c/Desktop/GHQ/MonteCarlo/MonteCarlo_1.png
"""


"""
Monte Carlo metode za optimizaciju, numericku integraciju i distribuciju verovatnoce.

simulacija nasumičnih uzoraka iz 39C7, pa poređenje empirijske distribucije lex-indeksa istorijskih izvlačenja sa simuliranom uniformnom referencom. Plus MC procena verovatnoće (numerička integracija) za nekoliko statistika krive f(t).


učitava loto7_4624_k43.csv
generiše 100_000 uniformnih Loto 7/39 kombinacija
poredi istorijske frekvencije brojeva sa uniformnom MC referencom
računa hot/cold z-score
radi MC procenu verovatnoća za sumu, odd/high/consecutive osobine
radi MC optimizaciju kandidata po empirijskom skoru
snima MonteCarlo_1.txt i MonteCarlo_1.png
prikazuje sliku pre snimanja


Monte Carlo generiše mnogo kandidata.
Svaki kandidat dobija skor iz:
istorijska frekvencija brojeva,
suma/odd/high/consecutive distribucija,
kazna za previše sličnosti sa starim kombinacijama,
Backtest kroz istoriju podešava težine skora.


Radi kao dobra MC verzija, ali nije još najbolja/optimizovana. 
Parametri su konzervativni i ručno podešeni:
MC_RUNS = 100_000 je OK za brz test, ali za stabilniji rang kandidata bih išao 500_000 ili 1_000_000.
Skor je heuristički: frekvencija brojeva + kazne za sumu, odd/high/consecutive. To je dobar start, ali težine nisu optimizovane.
Nema još backtest: ne znamo da li taj skor stvarno bolje pogađa sledeće kolo od uniformnog slučajnog uzorka.
"""
