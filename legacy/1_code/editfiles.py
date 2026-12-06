import json

# --- You can use relative paths now that the terminal is in the right directory ---
input_filename = 'conversation.jsonl'
output_filename = 'conversation_with_ids.jsonl'

id_counter = 1
processed_lines = 0
skipped_lines = 0

print(f"Processing {input_filename}...")

with open(input_filename, 'r', encoding='utf-8') as infile, \
     open(output_filename, 'w', encoding='utf-8') as outfile:
    for line in infile:
        # Use .strip() to remove leading/trailing whitespace (including newlines)
        # If the line is empty after stripping, skip it.
        if not line.strip():
            skipped_lines += 1
            continue

        try:
            # Parse the JSON line into a Python dictionary
            data = json.loads(line)

            # Add the new 'id' key-value pair
            data['id'] = id_counter

            # Convert the dictionary back to a JSON string
            modified_line = json.dumps(data)

            # Write the modified line to the output file, followed by a newline
            outfile.write(modified_line + '\n')

            # Increment the counter for the next line
            id_counter += 1
            processed_lines += 1

        except json.JSONDecodeError:
            # This will catch any line that is not valid JSON (e.g., corrupted data)
            print(f"Warning: Skipping malformed line: {line.strip()}")
            skipped_lines += 1

print(f"\n✅ Success!")
print(f"   - Processed {processed_lines} valid JSON lines.")
print(f"   - Skipped {skipped_lines} empty or invalid lines.")
print(f"   - Output saved to {output_filename}")
