import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
import anthropic

def normalize_text(text):
    """Normalize text for comparison (lowercase, remove extra spaces/punctuation)"""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[?,.]', '', text)
    return text

def find_similarity(text1, text2):
    """Calculate similarity ratio between two texts (0-1)"""
    return SequenceMatcher(None, normalize_text(text1), normalize_text(text2)).ratio()

def load_jsonl(filepath):
    """Load JSONL file and return list of records"""
    records = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        return None
    return records

def identify_duplicates(records, similarity_threshold=0.85):
    """
    Identify duplicate questions and answers
    Returns dict: {normalized_q: [list of record indices with this q]}
    """
    question_groups = defaultdict(list)
    answer_groups = defaultdict(list)
    
    print("🔍 Scanning for duplicate questions and answers...\n")
    
    for idx, record in enumerate(records):
        if 'conversations' in record:
            for conv in record['conversations']:
                # Handle both 'value' and other possible keys
                text = conv.get('value') or conv.get('text') or conv.get('content')
                
                if not text:
                    continue
                
                from_val = conv.get('from', '')
                
                if from_val == 'human':
                    norm_q = normalize_text(text)
                    question_groups[norm_q].append((idx, text))
                elif from_val == 'gpt':
                    norm_a = normalize_text(text)
                    answer_groups[norm_a].append((idx, text))
    
    # Find duplicates
    dup_questions = {k: v for k, v in question_groups.items() if len(v) > 1}
    dup_answers = {k: v for k, v in answer_groups.items() if len(v) > 1}
    
    print(f"📊 Found {len(dup_questions)} duplicate question patterns")
    print(f"📊 Found {len(dup_answers)} duplicate answer patterns\n")
    
    return dup_questions, dup_answers

def rewrite_with_claude(original_text, text_type="question"):
    """Use Claude API to rewrite text with different sentence structure"""
    client = anthropic.Anthropic()
    
    prompt = f"""Rewrite the following {text_type} with a completely different sentence structure and wording, 
but keep the exact same meaning. Do NOT add any new information. 
Return ONLY the rewritten text, nothing else.

Original {text_type}: {original_text}

Rewritten {text_type}:"""
    
    try:
        message = client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=500,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return message.content[0].text.strip()
    except Exception as e:
        print(f"Error calling Claude API: {e}")
        return original_text

def process_duplicates(records, dup_questions, dup_answers):
    """
    Process and rewrite duplicate questions and answers
    Keep first occurrence, rewrite subsequent ones
    """
    print("✏️  Processing duplicates...\n")
    
    processed_count = 0
    rewrite_map = {}
    
    # Process duplicate questions
    for norm_text, occurrences in dup_questions.items():
        print(f"📝 Question appears {len(occurrences)} times:")
        print(f"   Original: {occurrences[0][1][:60]}...\n")
        
        # Keep first, rewrite others
        for idx, (record_idx, original_text) in enumerate(occurrences[1:], 1):
            rewritten = rewrite_with_claude(original_text, "question")
            print(f"   Variant {idx}: {rewritten[:60]}...\n")
            rewrite_map[('q', record_idx, original_text)] = rewritten
            processed_count += 1
    
    # Process duplicate answers
    for norm_text, occurrences in dup_answers.items():
        print(f"📝 Answer appears {len(occurrences)} times:")
        print(f"   Original: {occurrences[0][1][:60]}...\n")
        
        # Keep first, rewrite others
        for idx, (record_idx, original_text) in enumerate(occurrences[1:], 1):
            rewritten = rewrite_with_claude(original_text, "answer")
            print(f"   Variant {idx}: {rewritten[:60]}...\n")
            rewrite_map[('a', record_idx, original_text)] = rewritten
            processed_count += 1
    
    return rewrite_map, processed_count

def apply_rewrites(records, rewrite_map):
    """Apply rewrites to records"""
    print("\n🔄 Applying rewrites to records...\n")
    
    for record in records:
        if 'conversations_1' in record:
            for conv in record['conversations']:
                from_val = conv.get('from', '')
                key_type = 'q' if from_val == 'human' else 'a'
                
                # Get the text value
                text_key = 'value'
                if 'value' not in conv and 'text' in conv:
                    text_key = 'text'
                elif 'value' not in conv and 'content' in conv:
                    text_key = 'content'
                
                if text_key not in conv:
                    continue
                
                original = conv[text_key]
                
                # Check if this exact text needs rewriting
                for (r_type, r_idx, r_text), rewritten in rewrite_map.items():
                    if r_type == key_type and r_text == original:
                        conv[text_key] = rewritten
                        break
    
    return records

def save_jsonl(records, output_filepath):
    """Save records to JSONL file"""
    try:
        with open(output_filepath, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record) + '\n')
        print(f"✅ File saved: {output_filepath}")
    except Exception as e:
        print(f"Error saving file: {e}")

def main():
    # Configuration
    input_file = "conversations.jsonl"  # Change this to your file
    output_file = "conversations_rewritten.jsonl"
    similarity_threshold = 0.85
    
    print("=" * 60)
    print("🚀 DUPLICATE Q&A DETECTOR AND REWRITER")
    print("=" * 60 + "\n")
    
    # Load file
    print(f"📂 Loading file: {input_file}")
    records = load_jsonl(input_file)
    if records is None:
        return
    print(f"✅ Loaded {len(records)} records\n")
    
    # Identify duplicates
    dup_questions, dup_answers = identify_duplicates(records, similarity_threshold)
    
    if not dup_questions and not dup_answers:
        print("✨ No duplicates found!")
        return
    
    # Process and rewrite duplicates
    rewrite_map, processed = process_duplicates(records, dup_questions, dup_answers)
    
    # Apply rewrites
    updated_records = apply_rewrites(records, rewrite_map)
    
    # Save updated file
    save_jsonl(updated_records, output_file)
    
    print("\n" + "=" * 60)
    print(f"✅ COMPLETE: {processed} duplicate texts rewritten")
    print("=" * 60)

if __name__ == "__main__":
    main()