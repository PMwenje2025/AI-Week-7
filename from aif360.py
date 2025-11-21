from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric
import matplotlib.pyplot as plt

# Load dataset
dataset = CompasDataset()

# Compute fairness metrics
metric = BinaryLabelDatasetMetric(dataset, unprivileged_groups=[{'race': 1}], privileged_groups=[{'race': 0}])

# Display fairness metrics
disparate_impact = metric.disparate_impact()
print("Disparate Impact: ", disparate_impact)

# Plot false positive rates by race
dataset.plot_metrics()
plt.show()
  
  # Visualize Disparate Impact
disparate_impact = metric.disparate_impact()
plt.bar(["Privileged", "Unprivileged"], [disparate_impact, 1-disparate_impact])
plt.title("Disparate Impact Comparison")
plt.ylabel("Disparate Impact Ratio")
plt.show()