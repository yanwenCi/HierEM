import matplotlib.pyplot as plt
import json

cnn_path = "/raid/candi/Wen/MultiReaders/checkpoints/CNN_loso0_loso_mean_results.txt"
hier_em_path = "/raid/candi/Wen/MultiReaders/checkpoints/HierEM_loso0_3_iterloso_mean_results.txt"
with open(cnn_path, "r") as f:
    cnn = f.readlines()['risk_coverage']

with open(hier_em_path, "r") as f:
    hier_em = f.readlines()['risk_coverage']
    

# Plot with coverage increasing left->right for readability
x = sorted(set(hier_em["coverages"]) & set(cnn["coverages"]))  # [0.5,0.6,...,1.0]

hier_em_map = dict(zip(hier_em["coverages"], hier_em["dice"]))
cnn_map     = dict(zip(cnn["coverages"], cnn["dice"]))

y_em  = [hier_em_map[c] for c in x]
y_cnn = [cnn_map[c] for c in x]

plt.figure(figsize=(6.5, 4.2))
plt.plot(x, y_em,  marker="o", label="Hier EM")
plt.plot(x, y_cnn, marker="o", label="CNN")
plt.xlabel("Coverage (retained voxels)")
plt.ylabel("Dice (on retained voxels)")
plt.title(f"Risk–Coverage Curves (uncertainty: {hier_em.get('uncertainty_mode','')})")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
