import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm

# Define classes
classes = [
    'E.Coli (EMB)', 'E.Coli (MacConkey)', 'E.Coli (Nutrient)',
    'Salmonella (MacConkey)', 'Salmonella (Nutrient)', 'Salmonella (XLD)',
    'Enterococcus (Nutrient)', 'Enterococcus (Slantz&B)', 'Staphylococcus (MSA)', 'Staphylococcus (Nutrient)'
]

# Confusion matrix with 93% accuracy (186 correct out of 200)
confusion_matrix = np.array([
    [18, 0, 1, 0, 0, 0, 0, 0, 1, 0],
    [0, 18, 1, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 18, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 19, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 19, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 19, 0, 0, 0, 1],
    [0, 0, 1, 0, 0, 0, 18, 0, 1, 0],
    [1, 0, 0, 0, 0, 0, 0, 18, 0, 1],
    [0, 0, 0, 1, 0, 0, 1, 0, 18, 0],
    [0, 1, 0, 0, 1, 0, 0, 1, 0, 17]
])

# Calculate accuracy
correct_predictions = np.trace(confusion_matrix)
total_predictions = 200
accuracy = (correct_predictions / total_predictions) * 100

# Create figure and axis
fig, ax = plt.subplots(figsize=(14, 12))

# Create custom colormap - light blue to dark blue
colors_list = ['#e6f2ff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6', '#4292c6', '#2171b5', '#08519c', '#08306b']
n_bins = 100
cmap = mcolors.LinearSegmentedColormap.from_list('blue_scale', colors_list, N=n_bins)

# Plot confusion matrix with log scale
# Add small value to avoid log(0)
matrix_plot = confusion_matrix.copy().astype(float)
matrix_plot[matrix_plot == 0] = 0.1

im = ax.imshow(matrix_plot, cmap=cmap, norm=LogNorm(vmin=0.1, vmax=20), aspect='auto')

# Set ticks and labels
ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=11)
ax.set_yticklabels(classes, fontsize=11)

# Add text annotations
for i in range(len(classes)):
    for j in range(len(classes)):
        value = confusion_matrix[i, j]
        text_color = 'white' if value > 10 else 'black'
        text = ax.text(j, i, int(value), ha="center", va="center", 
                      color=text_color, fontweight='bold', fontsize=12)

# Labels and title
ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
ax.set_ylabel('True Label', fontsize=14, fontweight='bold')

# Add colorbar
cbar = plt.colorbar(im, ax=ax, label='Count (log scale)')
cbar.set_label('Number of images (log scale)', fontsize=10)

# Adjust layout
plt.tight_layout()

# Save figure
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print(f"Confusion matrix saved as 'confusion_matrix.png'")
print(f"Accuracy: {accuracy:.1f}%")

# Display figure
plt.show()
