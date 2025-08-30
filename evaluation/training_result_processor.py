import os
import pandas as pd
import json
import re
from natsort import natsorted  # For natural sorting (pip install natsort)

def get_run_order(filename):
    """Extract run number from filename with priority to ordinal words"""
    num_map = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6}
    
    # Check for ordinal words (e.g., "first_run")
    lower_name = filename.lower()
    for word, num in num_map.items():
        if word in lower_name:
            return num
    
    # Check for numeric patterns (e.g., "run1")
    numbers = re.findall(r'run[\s_-]*(\d+)', lower_name)
    if numbers:
        return int(numbers[-1])
    
    # Fallback: Extract last number in filename
    all_numbers = re.findall(r'\d+', filename)
    return int(all_numbers[-1]) if all_numbers else 0  # 0 = unknown order

def process_and_sort_csvs(folder_path):
    """Process all CSVs in run order and sort final JSON by (run_number, step)"""
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")
    
    # Get algorithm name from folder
    algorithm = re.sub(r'[^a-zA-Z]', '', os.path.basename(folder_path)).lower()
    output_path = os.path.join(folder_path, f"{algorithm}_combined_200k_runs.json")
    print(f"Output path: {output_path}")
    # 1. Collect and sort files by run order
    csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    if not csv_files:
        raise ValueError(f"No CSV files found in: {folder_path}")
    
    # Sort files by detected run number
    csv_files_sorted = natsorted(
        csv_files,
        key=lambda x: get_run_order(x)
    )
    
    # 2. Process files in order
    merged_data = []
    print(f"{'Processing Order':^40}")
    print("-" * 40)
    for i, filename in enumerate(csv_files_sorted, 1):
        run_num = get_run_order(filename)
        file_path = os.path.join(folder_path, filename)
        
        try:
            df = pd.read_csv(file_path, index_col=0)
            df.reset_index(inplace=True)
            df['environment_name'] = 'single_intersection'
            df['run_number'] = run_num
            df['step'] = df.index  # Ensure 'step' is set correctly
            
            # Add to merged data
            records = df[['environment_name', 'run_number', 'step', 'reward']].to_dict('records')
            merged_data.extend(records)
            
            print(f"{i:>2}. {filename:<25} → Run {run_num:<2} ({len(records)} records)")
        except Exception as e:
            print(f"! Error in {filename}: {str(e)}")
    
    # 3. Ensure that 'run_number' and 'step' are integers
    for record in merged_data:
        record['run_number'] = int(record['run_number'])
        record['step'] = int(record['step'])
    
    # 4. Sort final data by (run_number, step)
    merged_data_sorted = sorted(
        merged_data,
        key=lambda x: (x['run_number'], x['step'])
    )
    
    # 5. Save sorted JSON
    with open(output_path, 'w') as f:
        json.dump(merged_data_sorted, f, indent=4)
    
    # Summary
    print("\n" + "=" * 40)
    print(f"{'Merge Complete':^40}")
    print("=" * 40)
    print(f"{'Total runs processed:':<20} {len(csv_files)}")
    print(f"{'Total records:':<20} {len(merged_data_sorted)}")
    print(f"\nOutput (sorted by run→step):")
    print(f"→ {output_path}")

if __name__ == "__main__":
    # Adjust the path for DQN, A2C and PPO training results paths
    folder_path = "/home/faruk/Desktop/group-project-rl-tlc-SS25/itc_rl_training_results/ppo"  # Update this path
    process_and_sort_csvs(folder_path)  # Fixed: Changed from merge_csv_to_json to process_and_sort_csvs
