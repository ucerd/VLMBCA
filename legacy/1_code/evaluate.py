import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from collections import defaultdict
import re
import argparse

# Set matplotlib font sizes globally
plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.titlesize': 20
})

# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_MODEL = "llava-hf/llava-1.5-7b-hf"
FINETUNED_MODEL_DIR = "./llava-bacterial-colonies-finetuned"
IMAGE_DIR = "./Images"
JSONL_PATH = "./conversations.jsonl"
RESULTS_DIR = "./evaluation_results"
USE_LORA = True

# Bacterial types
BACTERIA_TYPES = ["E_Coli", "Salmonella", "Enterococcus", "Staphylococcus"]
BACTERIA_NAMES = {
    "E_Coli": "E. Coli",
    "Salmonella": "Salmonella",
    "Enterococcus": "Enterococcus",
    "Staphylococcus": "Staphylococcus"
}


# ============================================================================
# MODEL LOADING
# ============================================================================
def load_model(use_finetuned=True, use_4bit=True):
    """Load LLaVA model"""
    print("\n" + "=" * 80)
    print("LOADING MODEL FOR EVALUATION")
    print("=" * 80)

    model_path = FINETUNED_MODEL_DIR if use_finetuned else BASE_MODEL
    model_name = "Fine-tuned" if use_finetuned else "Base"

    print(f"Model: {model_name}")
    print(f"Path: {model_path}")
    print(f"LoRA: {USE_LORA if use_finetuned else 'N/A'}")
    print(f"4-bit: {use_4bit}")

    # Load processor
    print("\nLoading processor...")
    try:
        processor = AutoProcessor.from_pretrained(model_path)
    except:
        processor = AutoProcessor.from_pretrained(BASE_MODEL)

    # Determine dtype
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        model_dtype = torch.bfloat16
        print("Using bfloat16 precision")
    else:
        model_dtype = torch.float16
        print("Using float16 precision")

    # Load model
    print("\nLoading model...")
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=model_dtype,
        )

        if use_finetuned and USE_LORA:
            model = AutoModelForVision2Seq.from_pretrained(
                BASE_MODEL,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, model_path)
            print("✓ LoRA adapters loaded")
        else:
            model = AutoModelForVision2Seq.from_pretrained(
                model_path,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
    else:
        if use_finetuned and USE_LORA:
            model = AutoModelForVision2Seq.from_pretrained(
                BASE_MODEL,
                torch_dtype=model_dtype,
                device_map="auto",
                trust_remote_code=True,
            )
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, model_path)
            model = model.merge_and_unload()
            print("✓ LoRA adapters merged")
        else:
            model = AutoModelForVision2Seq.from_pretrained(
                model_path,
                torch_dtype=model_dtype,
                device_map="auto",
                trust_remote_code=True,
            )

    model.eval()
    print("✓ Model loaded and ready")
    print("=" * 80 + "\n")

    return model, processor


# ============================================================================
# INFERENCE
# ============================================================================
def generate_response(model, processor, image_path, prompt, max_new_tokens=256):
    """Generate response for an image and prompt"""
    if not os.path.exists(image_path):
        return None

    image = Image.open(image_path).convert("RGB")
    conversation = f"USER: <image>\n{prompt}\nASSISTANT:"

    inputs = processor(
        text=conversation,
        images=image,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Deterministic for evaluation
            temperature=None,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id if hasattr(processor.tokenizer, 'pad_token_id') else None,
            eos_token_id=processor.tokenizer.eos_token_id if hasattr(processor.tokenizer, 'eos_token_id') else None,
        )

    full_response = processor.batch_decode(outputs, skip_special_tokens=True)[0]

    if "ASSISTANT:" in full_response:
        response = full_response.split("ASSISTANT:")[-1].strip()
    else:
        response = full_response.strip()

    if "USER:" in response:
        response = response.split("USER:")[0].strip()

    return response


# ============================================================================
# DATA LOADING
# ============================================================================
def load_evaluation_dataset(max_samples_per_bacteria=50):
    """Load evaluation dataset with ground truth labels"""
    print("\n" + "=" * 80)
    print("LOADING EVALUATION DATASET")
    print("=" * 80)

    eval_data = []

    # Load from JSONL and sample images
    with open(JSONL_PATH, 'r') as f:
        data = [json.loads(line) for line in f]

    # Group by bacteria type
    bacteria_groups = defaultdict(list)
    for item in data:
        image_name = os.path.basename(item['image'])
        bacteria_type = None

        for btype in BACTERIA_TYPES:
            if btype in image_name or btype.replace('_', ' ') in image_name:
                bacteria_type = btype
                break

        if bacteria_type:
            bacteria_groups[bacteria_type].append(item)

    # Sample from each bacteria type
    for bacteria_type, items in bacteria_groups.items():
        # Get unique images (avoid duplicate images)
        unique_images = {}
        for item in items:
            img_name = os.path.basename(item['image'])
            if img_name not in unique_images:
                unique_images[img_name] = item

        # Sample up to max_samples_per_bacteria
        sampled_items = list(unique_images.values())[:max_samples_per_bacteria]

        for item in sampled_items:
            # Find the full path
            image_name = os.path.basename(item['image'])
            image_path = None

            for root, dirs, files in os.walk(IMAGE_DIR):
                if image_name in files:
                    image_path = os.path.join(root, image_name)
                    break

            if image_path and os.path.exists(image_path):
                # Extract agar type from path
                agar_type = "Unknown"
                path_parts = image_path.split(os.sep)
                for part in path_parts:
                    if "Agar" in part:
                        agar_type = part
                        break

                eval_data.append({
                    'image_path': image_path,
                    'bacteria_type': bacteria_type,
                    'bacteria_name': BACTERIA_NAMES[bacteria_type],
                    'agar_type': agar_type,
                    'conversations': item['conversations']
                })

    print(f"Loaded {len(eval_data)} evaluation samples")
    for bacteria_type in BACTERIA_TYPES:
        count = sum(1 for x in eval_data if x['bacteria_type'] == bacteria_type)
        print(f"  - {BACTERIA_NAMES[bacteria_type]}: {count} samples")
    print("=" * 80 + "\n")

    return eval_data


# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================
def extract_bacteria_from_response(response, bacteria_types):
    """Extract mentioned bacteria from response"""
    response_lower = response.lower()
    mentioned = []

    for btype in bacteria_types:
        bname = BACTERIA_NAMES[btype].lower()
        # Check for bacteria name variations
        patterns = [
            bname,
            bname.replace('.', ''),
            bname.replace(' ', ''),
            btype.lower(),
            btype.replace('_', ' ').lower()
        ]

        if any(pattern in response_lower for pattern in patterns):
            mentioned.append(btype)

    return mentioned


def evaluate_identification(model, processor, eval_data):
    """Evaluate bacterial identification accuracy"""
    print("\n" + "=" * 80)
    print("RUNNING IDENTIFICATION EVALUATION")
    print("=" * 80 + "\n")

    y_true = []
    y_pred = []
    results = []

    for i, sample in enumerate(eval_data):
        print(f"Processing {i+1}/{len(eval_data)}: {sample['bacteria_name']}...", end='\r')

        # Generate response
        prompt = "What type of bacterial colonies do you see in this image?"
        response = generate_response(model, processor, sample['image_path'], prompt)

        if response is None:
            continue

        # Extract predicted bacteria
        mentioned_bacteria = extract_bacteria_from_response(response, BACTERIA_TYPES)

        # Determine prediction (first mentioned or "Unknown")
        if mentioned_bacteria:
            predicted = mentioned_bacteria[0]
        else:
            predicted = "Unknown"

        y_true.append(sample['bacteria_type'])
        y_pred.append(predicted)

        results.append({
            'image_path': sample['image_path'],
            'true_bacteria': sample['bacteria_type'],
            'predicted_bacteria': predicted,
            'agar_type': sample['agar_type'],
            'response': response,
            'correct': predicted == sample['bacteria_type']
        })

    print("\n✓ Identification evaluation complete\n")

    return y_true, y_pred, results


def evaluate_response_quality(model, processor, eval_data):
    """Evaluate response quality metrics"""
    print("\n" + "=" * 80)
    print("RUNNING RESPONSE QUALITY EVALUATION")
    print("=" * 80 + "\n")

    quality_metrics = {
        'response_lengths': [],
        'contains_color_info': [],
        'contains_morphology_info': [],
        'contains_agar_info': [],
        'bacteria_type': []
    }

    # Keywords for quality checks
    color_keywords = ['color', 'purple', 'black', 'pink', 'white', 'green', 'yellow', 'dark', 'light']
    morphology_keywords = ['colony', 'colonies', 'shape', 'size', 'morphology', 'round', 'irregular', 'smooth']
    agar_keywords = ['agar', 'medium', 'plate', 'emb', 'macconkey', 'nutrient']

    for i, sample in enumerate(eval_data):
        print(f"Processing {i+1}/{len(eval_data)}...", end='\r')

        # Test multiple prompts
        prompts = [
            "Describe the bacterial colonies in this image.",
            "What is the color and morphology of these colonies?",
            "What type of agar medium is this?"
        ]

        responses = []
        for prompt in prompts:
            response = generate_response(model, processor, sample['image_path'], prompt, max_new_tokens=200)
            if response:
                responses.append(response)

        if not responses:
            continue

        # Analyze combined responses
        combined_response = " ".join(responses).lower()

        quality_metrics['response_lengths'].append(np.mean([len(r.split()) for r in responses]))
        quality_metrics['contains_color_info'].append(
            any(keyword in combined_response for keyword in color_keywords)
        )
        quality_metrics['contains_morphology_info'].append(
            any(keyword in combined_response for keyword in morphology_keywords)
        )
        quality_metrics['contains_agar_info'].append(
            any(keyword in combined_response for keyword in agar_keywords)
        )
        quality_metrics['bacteria_type'].append(sample['bacteria_type'])

    print("\n✓ Quality evaluation complete\n")

    return quality_metrics


# ============================================================================
# VISUALIZATION AND REPORTING
# ============================================================================
def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot confusion matrix"""
    labels = sorted(list(set(y_true + y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Convert to percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=[BACTERIA_NAMES.get(l, l) for l in labels],
                yticklabels=[BACTERIA_NAMES.get(l, l) for l in labels],
                cbar_kws={'label': 'Percentage (%)'},
                ax=ax, linewidths=0.5, linecolor='gray')

    ax.set_xlabel('Predicted Bacteria Type', fontsize=16, fontweight='bold')
    ax.set_ylabel('True Bacteria Type', fontsize=16, fontweight='bold')
    ax.set_title('Confusion Matrix - Bacterial Identification', fontsize=20, fontweight='bold', pad=20)

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Confusion matrix saved to {save_path}")


def plot_per_class_metrics(y_true, y_pred, save_path):
    """Plot per-class precision, recall, F1-score"""
    labels = sorted(list(set(y_true)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 8))

    bars1 = ax.bar(x - width, precision, width, label='Precision', color='#2E86AB')
    bars2 = ax.bar(x, recall, width, label='Recall', color='#A23B72')
    bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#F18F01')

    ax.set_xlabel('Bacteria Type', fontsize=16, fontweight='bold')
    ax.set_ylabel('Score', fontsize=16, fontweight='bold')
    ax.set_title('Per-Class Performance Metrics', fontsize=20, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([BACTERIA_NAMES.get(l, l) for l in labels], rotation=45, ha='right')
    ax.legend(fontsize=16, loc='upper right')
    ax.set_ylim([0, 1.1])
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=14)

    autolabel(bars1)
    autolabel(bars2)
    autolabel(bars3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Per-class metrics saved to {save_path}")


def plot_response_quality(quality_metrics, save_path):
    """Plot response quality metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Average response length by bacteria type
    bacteria_types = sorted(list(set(quality_metrics['bacteria_type'])))
    avg_lengths = []
    for btype in bacteria_types:
        indices = [i for i, b in enumerate(quality_metrics['bacteria_type']) if b == btype]
        avg_length = np.mean([quality_metrics['response_lengths'][i] for i in indices])
        avg_lengths.append(avg_length)

    axes[0, 0].bar([BACTERIA_NAMES[bt] for bt in bacteria_types], avg_lengths, color='#06A77D')
    axes[0, 0].set_xlabel('Bacteria Type', fontsize=16, fontweight='bold')
    axes[0, 0].set_ylabel('Avg. Response Length (words)', fontsize=16, fontweight='bold')
    axes[0, 0].set_title('Average Response Length', fontsize=18, fontweight='bold')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(axis='y', alpha=0.3, linestyle='--')

    # 2. Information completeness
    info_types = ['Color Info', 'Morphology Info', 'Agar Info']
    percentages = [
        np.mean(quality_metrics['contains_color_info']) * 100,
        np.mean(quality_metrics['contains_morphology_info']) * 100,
        np.mean(quality_metrics['contains_agar_info']) * 100
    ]

    bars = axes[0, 1].bar(info_types, percentages, color=['#E63946', '#F77F00', '#06A77D'])
    axes[0, 1].set_ylabel('Percentage (%)', fontsize=16, fontweight='bold')
    axes[0, 1].set_title('Information Completeness', fontsize=18, fontweight='bold')
    axes[0, 1].set_ylim([0, 110])
    axes[0, 1].grid(axis='y', alpha=0.3, linestyle='--')

    for bar in bars:
        height = bar.get_height()
        axes[0, 1].annotate(f'{height:.1f}%',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=14)

    # 3. Response length distribution
    axes[1, 0].hist(quality_metrics['response_lengths'], bins=20, color='#457B9D', edgecolor='black')
    axes[1, 0].set_xlabel('Response Length (words)', fontsize=16, fontweight='bold')
    axes[1, 0].set_ylabel('Frequency', fontsize=16, fontweight='bold')
    axes[1, 0].set_title('Response Length Distribution', fontsize=18, fontweight='bold')
    axes[1, 0].axvline(np.mean(quality_metrics['response_lengths']),
                       color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(quality_metrics["response_lengths"]):.1f}')
    axes[1, 0].legend(fontsize=14)
    axes[1, 0].grid(axis='y', alpha=0.3, linestyle='--')

    # 4. Overall quality score by bacteria
    quality_scores = []
    for btype in bacteria_types:
        indices = [i for i, b in enumerate(quality_metrics['bacteria_type']) if b == btype]
        score = np.mean([
            np.mean([quality_metrics['contains_color_info'][i] for i in indices]),
            np.mean([quality_metrics['contains_morphology_info'][i] for i in indices]),
            np.mean([quality_metrics['contains_agar_info'][i] for i in indices])
        ]) * 100
        quality_scores.append(score)

    axes[1, 1].bar([BACTERIA_NAMES[bt] for bt in bacteria_types], quality_scores, color='#BC4749')
    axes[1, 1].set_xlabel('Bacteria Type', fontsize=16, fontweight='bold')
    axes[1, 1].set_ylabel('Quality Score (%)', fontsize=16, fontweight='bold')
    axes[1, 1].set_title('Overall Quality Score', fontsize=18, fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].set_ylim([0, 110])
    axes[1, 1].grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Quality metrics saved to {save_path}")


def plot_accuracy_summary(y_true, y_pred, save_path):
    """Plot overall accuracy summary"""
    overall_accuracy = accuracy_score(y_true, y_pred) * 100

    # Per-bacteria accuracy
    bacteria_types = sorted(list(set(y_true)))
    accuracies = []
    for btype in bacteria_types:
        indices = [i for i, label in enumerate(y_true) if label == btype]
        if indices:
            correct = sum(1 for i in indices if y_pred[i] == y_true[i])
            acc = (correct / len(indices)) * 100
            accuracies.append(acc)
        else:
            accuracies.append(0)

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']
    bars = ax.barh([BACTERIA_NAMES[bt] for bt in bacteria_types], accuracies, color=colors)

    ax.set_xlabel('Accuracy (%)', fontsize=16, fontweight='bold')
    ax.set_ylabel('Bacteria Type', fontsize=16, fontweight='bold')
    ax.set_title(f'Identification Accuracy by Bacteria Type\nOverall Accuracy: {overall_accuracy:.2f}%',
                 fontsize=20, fontweight='bold', pad=20)
    ax.set_xlim([0, 110])
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # Add value labels
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        ax.text(acc + 2, bar.get_y() + bar.get_height()/2,
               f'{acc:.1f}%', va='center', fontsize=16, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Accuracy summary saved to {save_path}")


def generate_report(y_true, y_pred, results, quality_metrics, save_path):
    """Generate detailed evaluation report"""
    overall_accuracy = accuracy_score(y_true, y_pred) * 100

    labels = sorted(list(set(y_true)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    report = []
    report.append("=" * 80)
    report.append("BACTERIAL COLONY IDENTIFICATION - EVALUATION REPORT")
    report.append("=" * 80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Model: Fine-tuned LLaVA for Bacterial Colony Analysis")
    report.append(f"Total Samples: {len(y_true)}")
    report.append(f"\n{'='*80}\n")

    # Overall metrics
    report.append("OVERALL PERFORMANCE")
    report.append("-" * 80)
    report.append(f"Overall Accuracy: {overall_accuracy:.2f}%")
    report.append(f"Macro-averaged Precision: {np.mean(precision):.4f}")
    report.append(f"Macro-averaged Recall: {np.mean(recall):.4f}")
    report.append(f"Macro-averaged F1-Score: {np.mean(f1):.4f}")
    report.append(f"\n{'='*80}\n")

    # Per-class metrics
    report.append("PER-CLASS PERFORMANCE")
    report.append("-" * 80)
    for i, label in enumerate(labels):
        report.append(f"\n{BACTERIA_NAMES.get(label, label)}:")
        report.append(f"  Samples: {support[i]}")
        report.append(f"  Precision: {precision[i]:.4f}")
        report.append(f"  Recall: {recall[i]:.4f}")
        report.append(f"  F1-Score: {f1[i]:.4f}")

    report.append(f"\n{'='*80}\n")

    # Response quality metrics
    report.append("RESPONSE QUALITY METRICS")
    report.append("-" * 80)
    report.append(f"Average Response Length: {np.mean(quality_metrics['response_lengths']):.1f} words")
    report.append(f"Responses with Color Information: {np.mean(quality_metrics['contains_color_info'])*100:.1f}%")
    report.append(f"Responses with Morphology Information: {np.mean(quality_metrics['contains_morphology_info'])*100:.1f}%")
    report.append(f"Responses with Agar Information: {np.mean(quality_metrics['contains_agar_info'])*100:.1f}%")

    report.append(f"\n{'='*80}\n")

    # Classification report
    report.append("DETAILED CLASSIFICATION REPORT")
    report.append("-" * 80)
    report.append(classification_report(y_true, y_pred,
                                       target_names=[BACTERIA_NAMES.get(l, l) for l in labels],
                                       zero_division=0))

    report.append(f"{'='*80}\n")

    # Error analysis
    report.append("ERROR ANALYSIS")
    report.append("-" * 80)
    errors = [r for r in results if not r['correct']]
    report.append(f"Total Errors: {len(errors)}")

    if errors:
        report.append("\nMisclassifications:")
        error_summary = defaultdict(int)
        for error in errors:
            key = f"{BACTERIA_NAMES[error['true_bacteria']]} → {BACTERIA_NAMES.get(error['predicted_bacteria'], error['predicted_bacteria'])}"
            error_summary[key] += 1

        for error_type, count in sorted(error_summary.items(), key=lambda x: x[1], reverse=True):
            report.append(f"  {error_type}: {count}")

    report.append(f"\n{'='*80}")

    # Save report
    with open(save_path, 'w') as f:
        f.write('\n'.join(report))

    print(f"✓ Evaluation report saved to {save_path}")

    # Also print to console
    print("\n" + "\n".join(report))


def save_detailed_results(results, save_path):
    """Save detailed results to JSON"""
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Detailed results saved to {save_path}")


# ============================================================================
# MAIN EVALUATION
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Comprehensive evaluation of fine-tuned LLaVA model")
    parser.add_argument("--base", action="store_true", help="Evaluate base model instead of fine-tuned")
    parser.add_argument("--samples", type=int, default=50, help="Max samples per bacteria type (default: 50)")
    parser.add_argument("--skip-quality", action="store_true", help="Skip quality evaluation (faster)")

    args = parser.parse_args()

    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = "base" if args.base else "finetuned"
    results_dir = os.path.join(RESULTS_DIR, f"{model_type}_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("=" * 80)
    print(f"Model Type: {model_type}")
    print(f"Results Directory: {results_dir}")
    print(f"Max Samples per Bacteria: {args.samples}")
    print("=" * 80 + "\n")

    # Load model
    model, processor = load_model(use_finetuned=not args.base)

    # Load evaluation dataset
    eval_data = load_evaluation_dataset(max_samples_per_bacteria=args.samples)

    # Run identification evaluation
    y_true, y_pred, results = evaluate_identification(model, processor, eval_data)

    # Run quality evaluation
    if not args.skip_quality:
        quality_metrics = evaluate_response_quality(model, processor, eval_data)
    else:
        quality_metrics = {
            'response_lengths': [],
            'contains_color_info': [],
            'contains_morphology_info': [],
            'contains_agar_info': [],
            'bacteria_type': []
        }
        print("\n⚠ Skipped quality evaluation\n")

    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80 + "\n")

    plot_confusion_matrix(y_true, y_pred, os.path.join(results_dir, "confusion_matrix.png"))
    plot_per_class_metrics(y_true, y_pred, os.path.join(results_dir, "per_class_metrics.png"))
    plot_accuracy_summary(y_true, y_pred, os.path.join(results_dir, "accuracy_summary.png"))

    if not args.skip_quality and quality_metrics['response_lengths']:
        plot_response_quality(quality_metrics, os.path.join(results_dir, "response_quality.png"))

    # Generate report
    print("\n" + "=" * 80)
    print("GENERATING REPORT")
    print("=" * 80 + "\n")

    generate_report(y_true, y_pred, results, quality_metrics,
                   os.path.join(results_dir, "evaluation_report.txt"))

    # Save detailed results
    save_detailed_results(results, os.path.join(results_dir, "detailed_results.json"))

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"\nAll results saved to: {results_dir}")
    print(f"  - confusion_matrix.png")
    print(f"  - per_class_metrics.png")
    print(f"  - accuracy_summary.png")
    if not args.skip_quality:
        print(f"  - response_quality.png")
    print(f"  - evaluation_report.txt")
    print(f"  - detailed_results.json")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    if not os.path.exists(FINETUNED_MODEL_DIR):
        print(f"⚠️  Warning: Fine-tuned model not found at {FINETUNED_MODEL_DIR}")
        print("Please train the model first or use --base flag to evaluate base model")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
    else:
        print("⚠️  Warning: No GPU detected. Evaluation will be slow.\n")

    main()
