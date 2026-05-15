#!/bin/bash

# Usage: ./draw_tensor_lifecycle.sh <path_to_tensor_lifecycle.txt> [output_dir]
# Example: ./draw_tensor_lifecycle.sh data/ResNet_tensor_lifecycle.txt
# Example: ./draw_tensor_lifecycle.sh data/ResNet_tensor_lifecycle.sh ./my_output

set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path_to_tensor_lifecycle.txt> [output_dir]"
    exit 1
fi

INPUT_TXT="$1"

if [ ! -f "$INPUT_TXT" ]; then
    echo "Error: File not found: $INPUT_TXT"
    exit 1
fi

# Extract model name from filename, e.g., ResNet_tensor_lifecycle.txt -> ResNet
BASENAME=$(basename "$INPUT_TXT")
MODEL_NAME="${BASENAME%%_tensor_lifecycle.txt}"

if [ -z "$MODEL_NAME" ] || [ "$MODEL_NAME" = "$BASENAME" ]; then
    echo "Warning: Could not extract model name from filename. Using full basename: $BASENAME"
    MODEL_NAME="${BASENAME%.txt}"
fi

# Determine script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Output directory: default to "figures" under script directory
if [ -n "$2" ]; then
    OUTPUT_DIR="$2"
else
    OUTPUT_DIR="${SCRIPT_DIR}/figures"
fi

# Ensure output directory exists
mkdir -p "$OUTPUT_DIR"

# Output paths
OUTPUT_CSV="${SCRIPT_DIR}/${MODEL_NAME}_parsed_tensor_lifecycle.csv"
OUTPUT_CDF="${OUTPUT_DIR}/${MODEL_NAME}_tensor_inactive_periods_cdf_exclude_zero.png"
OUTPUT_SCATTER="${OUTPUT_DIR}/${MODEL_NAME}_tensor_size_vs_inactive_time.png"

echo "Processing model: $MODEL_NAME"
echo "Input: $INPUT_TXT"
echo "Output CSV: $OUTPUT_CSV"
echo "Output CDF plot: $OUTPUT_CDF"
echo "Output scatter plot: $OUTPUT_SCATTER"

PYTHON_BIN="/opt/miniconda3/envs/DNN-analyzer/bin/python"

# Step 1: Parse txt to CSV
"$PYTHON_BIN" "${SCRIPT_DIR}/lifecycle_CDF.py" -i "$INPUT_TXT" -o "$OUTPUT_CSV"

# Step 2: Draw CDF plot
"$PYTHON_BIN" "${SCRIPT_DIR}/draw_lifecycle_CDF.py" -i "$OUTPUT_CSV" -o "$OUTPUT_CDF" -m "$MODEL_NAME"

# Step 3: Draw size vs inactive time scatter plot
"$PYTHON_BIN" "${SCRIPT_DIR}/draw_size_time.py" -i "$OUTPUT_CSV" -o "$OUTPUT_SCATTER" -m "$MODEL_NAME"

echo "All plots generated successfully for model: $MODEL_NAME"
