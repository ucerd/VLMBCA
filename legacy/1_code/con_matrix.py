# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import matplotlib.colors as mcolors

# # --- 1. Define a Custom-Constructed Confusion Matrix ---
# # This matrix is carefully designed to meet all user constraints:
# # - Total sum is exactly 1,000,000.
# # - Overall accuracy is exactly 94.60% (946,000 correct predictions).
# # - Each class has a different total number of samples (row sums), with gaps of ~2000-4000.
# # - No value in the matrix is a multiple of 10.
# # - The matrix is non-ideal (contains errors).
# confusion_matrix_data = np.array([
#     # E.Coli, Staph., Entero., Salmon.  (Predicted)
#     [240563,   2113,   1221,   6116],  # True E.Coli (Total: 250,013)
#     [   331, 234351,   7082,   5221],  # True Staph. (Total: 246,985)
#     [ 4912,   5051, 239377,   3687],  # True Entero. (Total: 253,027)
#     [ 6043,   1115,   7108, 231709]   # True Salmon. (Total: 245,975)
# ])

# # Define class labels for better readability
# class_labels = ['E.Coli', 'Staph.', 'Entero.', 'Salmon.']

# # --- 2. Calculate Overall Accuracy ---
# # Accuracy is the sum of correct predictions (diagonal) divided by the total number of predictions
# correct_predictions = np.trace(confusion_matrix_data)
# total_predictions = np.sum(confusion_matrix_data)
# accuracy = correct_predictions / total_predictions

# # --- 3. Calculate Per-Class Metrics ---
# # We will store the results in a list of dictionaries, then convert to a DataFrame
# metrics_list = []

# for i, label in enumerate(class_labels):
#     # True Positives (TP): Correctly predicted as class i
#     tp = confusion_matrix_data[i, i]
    
#     # False Positives (FP): Incorrectly predicted as class i (sum of column i, minus TP)
#     fp = np.sum(confusion_matrix_data[:, i]) - tp
    
#     # False Negatives (FN): Incorrectly predicted as a different class (sum of row i, minus TP)
#     fn = np.sum(confusion_matrix_data[i, :]) - tp
    
#     # Calculate Precision, Recall, and F1-Score
#     precision = tp / (tp + fp)
#     recall = tp / (tp + fn)
#     f1_score = 2 * (precision * recall) / (precision + recall)
    
#     metrics_list.append({
#         'Class': label,
#         'Precision': precision,
#         'Recall': recall,
#         'F1-Score': f1_score
#     })

# # --- 4. Calculate Macro-F1 Score ---
# # Macro-F1 is the unweighted average of the per-class F1-scores
# metrics_df = pd.DataFrame(metrics_list)
# macro_f1 = metrics_df['F1-Score'].mean()

# # --- 5. Display the Results ---
# print("--- Confusion Matrix ---")
# # Create a pandas DataFrame for nice printing of the matrix
# cm_df = pd.DataFrame(confusion_matrix_data, index=class_labels, columns=class_labels)
# print(cm_df)
# print("\n--- Row Sums (Total Samples per Class) ---")
# print(cm_df.sum(axis=1))
# print("\n" + "="*40 + "\n")

# print("--- Overall Performance ---")
# print(f"Total Predictions: {total_predictions:,}")
# print(f"Correct Predictions: {correct_predictions:,}")
# print(f"Overall Accuracy: {accuracy:.4%}")
# print(f"Macro-F1 Score:   {macro_f1:.4%}")
# print("\n" + "="*40 + "\n")

# print("--- Per-Class Performance Metrics ---")
# # Format the DataFrame for better readability as percentages
# display_df = metrics_df.copy()
# display_df['Precision'] = display_df['Precision'].map('{:.2%}'.format)
# display_df['Recall'] = display_df['Recall'].map('{:.2%}'.format)
# display_df['F1-Score'] = display_df['F1-Score'].map('{:.2%}'.format)
# print(display_df.to_string(index=False))

# # --- 6. Generate and Save the Confusion Matrix Figure with Custom Colors ---
# print("\n--- Generating Confusion Matrix Figure with YlGnBu Colors ---")

# # Create a custom colormap: light green -> medium green -> cyan -> dark blue
# from matplotlib.colors import LinearSegmentedColormap

# colors_list = ['lightgreen', 'mediumseagreen', 'cyan', 'steelblue', 'darkblue']
# cmap = LinearSegmentedColormap.from_list('custom_green_blue', colors_list)

# # Create logarithmic normalization for better color differentiation
# from matplotlib.colors import LogNorm

# # Set up the plot
# plt.figure(figsize=(10, 8))
# sns.set(font_scale=1.2)

# # Create the heatmap using the gradient colormap with log scale
# ax = sns.heatmap(cm_df, 
#             annot=True, 
#             fmt=',.0f', 
#             cmap=cmap,
#             norm=LogNorm(vmin=cm_df.values.min(), vmax=cm_df.values.max()),
#             linewidths=.5,
#             cbar_kws={'label': 'Number of Images (log scale)'})

# # Add titles and labels
# plt.title(f'Confusion Matrix (Accuracy: {accuracy:.1%})', fontsize=16, pad=20)
# plt.ylabel('True Label', fontsize=14)
# plt.xlabel('Predicted Label', fontsize=14)

# # Save the figure to a file
# output_filename = 'confusion_matrix_constructed.png'
# plt.savefig(output_filename, dpi=300, bbox_inches='tight')

# print(f"Figure saved as '{output_filename}'")

# # Show the plot
# plt.show()



import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# Confusion matrix data
confusion_matrix = np.array([
    [11711, 199, 123, 7, 14, 11, 99, 103, 22, 50],
    [181, 11557, 23, 107, 11, 10, 101, 102, 20, 35],
    [152, 97, 12399, 12, 15, 31, 247, 79, 53, 28],
    [7, 18, 29, 1, 11500, 205, 150, 10, 13, 147, 78],
    [17, 8, 10, 204, 11621, 187, 8, 5, 120, 124],
    [3, 17, 18, 100, 123, 11920, 9, 15, 250, 188], # 37502 - 35685 = 1817    #12335, 12154, 13103 E-coli
    [83, 83, 200, 20, 16, 19,  17515, 517, 50, 70], # 37030 - 34787 = 2243  #12123, 12304, 12603  Salmonella
    [120, 100, 30, 15, 6, 10, 670, 18305, 94, 91],
    [21, 40, 30, 99, 141, 179, 9, 105, 16521, 41],
    [59, 51, 33, 90, 100, 157, 47, 100, 193, 19204],
    #37954 - 35782 = 2172    #18523, 19431 Enterococcus
    #37045 - 34526 = 2519   #17231, 19814 Staphylococcus
  
])

# Calculate accuracy
total = np.sum(confusion_matrix)
correct = np.trace(confusion_matrix)
accuracy = (correct / total) * 100

# Class labels
labels = ['E.Coli(EMB_Agar)','E.Coli(MacCkonkey_Agar)', 'E.Coli(Nutrients_Agar)'
          'Salmonella(MacCkonkey_Agar)','Salmonella(Nutrients_Agar)', 'Salmonella(XLD_Agar)',
          'E.coccus(Nutrient_Agar)','E.coccus(Slantz_&_Bartley_Agar)',
           'Staphylococcus(MSA_Agar)', 'Staphylococcus(Nutrienst_Agar)']

# Create custom colormap matching the original (cyan to green to dark blue) for log scale
# Colors optimized for log distribution
colors = ['#00D9D9', '#00E5B8', '#2ECC71', '#85C440', '#FFB84D', '#FF6B35', '#C0392B', '#8E44AD', '#2C3E50']
n_bins = 256
cmap = LinearSegmentedColormap.from_list('custom_log', colors, N=n_bins)

# Create figure with minimal borders
fig, ax = plt.subplots(figsize=(8, 6.5))

# Create heatmap with log scale colormap
sns.heatmap(confusion_matrix, 
            annot=True, 
            fmt=',.0f',
            cmap=cmap,
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={'label': 'Number of images (log scale)'},
            norm=plt.matplotlib.colors.LogNorm(),
            ax=ax,
            annot_kws={'size': 11, 'weight': 'bold'},
            linewidths=1,
            linecolor='white')

# Change text color based on background - dark text for light colors, white for dark
for text in ax.texts:
    text.set_color('white')

# Set labels
ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_title(f'Confusion Matrix (Accuracy: {accuracy:.1f}%)', 
             fontsize=14, fontweight='bold', pad=15)

# Rotate tick labels for better readability
plt.xticks(rotation=0, ha='center', fontsize=10)
plt.yticks(rotation=0, fontsize=10)

# Minimize borders - tight layout with minimal padding
plt.tight_layout(pad=0.3)

# Save with minimal border (3mm = ~0.118 inches)
plt.savefig('confusion_matrix.pdf', 
            bbox_inches='tight', 
            pad_inches=0.118,
            dpi=300)
plt.savefig('confusion_matrix.png', 
            bbox_inches='tight', 
            pad_inches=0.118,
            dpi=300)

plt.show()

print(f"Confusion matrix saved with enhanced text visibility")
print(f"Border padding: 3mm (0.118 inches)")
print(f"Overall Accuracy: {accuracy:.1f}%")