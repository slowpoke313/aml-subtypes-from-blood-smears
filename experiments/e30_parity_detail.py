"""Per-fold detail of the E30 primary arm against the stored E22 folds.
python experiments/e30_parity_detail.py   (run from the repository folder)"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
E22 = ROOT / "experiment22_output"
E30 = ROOT / "experiment30_output" / "internal" / "primary"
man = json.load(open(ROOT / "experiment14_output/features/facebook_dinov2-base_mll23-adapted/feature_manifest.json"))
man.sort(key=lambda e: (e["class_name"], e["patient_key"]))
keys = [e["patient_key"] for e in man]
print(f"{'fold':<7}{'C':>7}{'max|dlogit|':>13}{'flips':>7}")
for r in range(5):
    for f in range(5):
        ref = json.load(open(E22 / f"repeat_{r}" / f"fold_{f}" / "E14_MLL23_Adapted+E7.json"))
        mine = json.load(open(E30 / f"r{r}_f{f}.json"))
        by = {p["patient_key"]: p for p in ref["predictions"]}
        L = np.asarray(mine["test_logits"], float).reshape(-1, 5)
        d, flips = 0.0, []
        for row, i in enumerate(mine["test_indices"]):
            p = by[keys[int(i)]]
            d = max(d, float(np.max(np.abs(np.asarray(p["mean_logits"]) - L[row]))))
            if int(p["prediction"]) != int(np.argmax(L[row])):
                srt = np.sort(L[row])
                flips.append((keys[int(i)], float(srt[-1] - srt[-2])))
        mark = "  <--" if d > 1e-6 else ""
        print(f"r{r} f{f:<4}{mine['selected_C']:>7g}{d:>13.2e}{len(flips):>7}{mark}")
        for k, gap in flips:
            print(f"        flipped patient {k}: top-2 logit gap in E30 = {gap:.4f}")
