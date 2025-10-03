#!/bin/bash

# Run MedAgents with Memory Integration
# This script demonstrates how to use the new memory-enhanced MedAgents

echo "=== MedAgents with Memory Integration ==="
echo "This will run MedAgents with CBR memory on a small subset of questions"
echo ""

# Set environment variables for memory configuration
export MEDAGENTS_MEMORY_PATH="./memory/medagents_cases.jsonl"
export MEMORY_TOP_K="6"
export MEMORY_DEVICE="auto"

# Create memory directory if it doesn't exist
mkdir -p ./memory

echo "Memory configuration:"
echo "  Memory file: $MEDAGENTS_MEMORY_PATH"
echo "  Top-K retrieval: $MEMORY_TOP_K"
echo "  Device: $MEMORY_DEVICE"
echo ""

# Run with different methods to demonstrate memory integration
echo "1. Running baseline method (for memory seeding)..."
python medagents_with_memory.py \
    --model_name chatgpt \
    --dataset_name MedQA \
    --method syn_verif \
    --start_pos 0 \
    --end_pos 5 \
    --output_files_folder ./outputs/MedQA \
    --memory_path ./memory/medagents_cases.jsonl

echo ""
echo "2. Running with memory enhancement (should show retrieval)..."
python medagents_with_memory.py \
    --model_name chatgpt \
    --dataset_name MedQA \
    --method syn_verif \
    --start_pos 5 \
    --end_pos 10 \
    --output_files_folder ./outputs/MedQA \
    --memory_path ./memory/medagents_cases.jsonl

echo ""
echo "=== Memory Integration Complete ==="
echo "Check the output files in ./outputs/MedQA/ for results"
echo "Check ./memory/medagents_cases.jsonl for stored cases"