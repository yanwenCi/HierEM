import matplotlib.pyplot as plt

# Hier EM (first one)
cnn = {
    "coverages": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
    "dice": [0.4394710376023256, 0.45444190290956704, 0.45882511557382405,
             0.4582309462402251, 0.4603461928757471, 0.4751437802197276],
    "uncertainty_mode": "entropy",
}

# CNN (last one)
hier_em = {
    "coverages": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
    "dice": [0.46596822896988516, 0.48530344721431073, 0.48666950802146275,
             0.4741319669980347, 0.45100834371168946, 0.414027116618182],
    "uncertainty_mode": "entropy",
}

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
plt.savefig("risk_coverage_curves.png")
