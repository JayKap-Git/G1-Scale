# G1-Scale: Tool-Augmented LLM for Graph Reasoning

A comprehensive prototype system for evaluating Large Language Models (LLMs) on graph reasoning tasks using a tool-augmented approach. This project implements a ReAct-style agent that uses a Graph Traversal Tool (GTT) to solve graph problems including shortest path finding, diameter estimation, and connected components detection.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [CLI Demos](#cli-demos)
  - [Interactive Streamlit App](#interactive-streamlit-app)
  - [Jupyter Notebook](#jupyter-notebook)
- [Training Pipeline](#training-pipeline)
- [Evaluation Pipeline](#evaluation-pipeline)
- [Datasets](#datasets)
- [Supported Models](#supported-models)
- [Graph Tasks](#graph-tasks)
- [Architecture](#architecture)
- [Documentation](#documentation)
- [Contributing](#contributing)

## 🎯 Overview

This project implements a tool-augmented LLM system for graph reasoning tasks. The system combines:

- **Graph Traversal Tool (GTT)**: A NetworkX-based tool that provides graph operations
- **ReAct Agent**: A reasoning and acting loop that uses LLMs to plan tool usage
- **Multi-Model Support**: Evaluation across multiple open-source LLMs (TinyLlama, Qwen, Mistral, etc.)
- **Comprehensive Evaluation**: Standardized datasets for both small and large graphs

The system demonstrates how tool augmentation can significantly improve LLM performance on graph reasoning tasks, especially for large graphs that exceed context window limits.

## ✨ Features

- **🔧 Tool-Augmented Reasoning**: LLMs use a Graph Traversal Tool (GTT) to explore graphs of any size
- **📊 Multi-Model Evaluation**: Compare performance across multiple open-source LLMs
- **📈 Comprehensive Datasets**: 
  - Small graph evaluation dataset (270 samples)
  - Large graph evaluation dataset (224 samples, up to 20k nodes)
- **🎓 Training Support**: Supervised Fine-Tuning (SFT) and Reinforcement Learning (RLVR) pipelines
- **🔍 Three Graph Tasks**: Shortest path, diameter estimation, connected components
- **🌐 Interactive UI**: Streamlit web interface for interactive testing
- **📓 Jupyter Notebooks**: Interactive exploration and demos
- **⚡ MPS Support**: Optimized for Apple Silicon (MPS) acceleration

## 🚀 Installation

### Prerequisites

- Python 3.8+
- macOS with Apple Silicon (for MPS support) or Linux/Windows with CUDA
- 8GB+ RAM (16GB+ recommended for larger models)

### Setup

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd "/Users/jayantkapoor/G1-Scale"
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify MPS support** (macOS only):
   ```bash
   python scripts/check_mps.py
   ```

## 🏃 Quick Start

### Basic CLI Demo

Run a simple shortest path task:
```bash
python demo.py shortest_path --graph ego-facebook-small --src 0 --dst 9
```

Run diameter estimation:
```bash
python demo.py diameter --graph ego-facebook-small
```

Run connected components:
```bash
python demo.py components --graph ca-grqc-small
```

### Advanced Demo with LLM

Using a stub backend (no model download):
```bash
python advanced_demo.py shortest_path --graph ego-facebook-medium --src 0 --dst 14 --backend stub
```

Using TinyLlama 1.1B (downloads ~2GB on first run):
```bash
python advanced_demo.py shortest_path --graph ego-facebook-medium --src 0 --dst 14 --backend tiny-llama
```

### Interactive Streamlit App

Launch the interactive web interface:
```bash
streamlit run streamlit_test_model.py
```

This opens a web UI where you can:
- Select from multiple models
- Choose graph tasks and graphs
- Compare tool-based vs raw LLM approaches
- View detailed metrics and traces

## 📁 Project Structure

```
.
├── src/                          # Main source code
│   ├── agent.py                  # Tool-use agent wrapper
│   ├── agent_llm.py             # ReAct loop with LLM backends
│   ├── eval.py                  # Evaluation metrics
│   ├── eval_pipeline.py         # Evaluation pipeline
│   ├── eval_multi_model.py      # Multi-model evaluation
│   ├── eval_raw_llm.py          # Raw LLM evaluation (no tools)
│   ├── run_experiment.py        # Experiment runner
│   ├── train_sft.py             # Supervised fine-tuning
│   ├── train_rl.py              # Reinforcement learning (RLVR)
│   ├── data/
│   │   └── graphs.py            # Graph loading utilities
│   ├── gtt/
│   │   └── tool.py              # Graph Traversal Tool (GTT)
│   └── models/
│       ├── llm.py               # LLM backends (stub, transformers)
│       └── model_registry.py   # Model registry for multi-model eval
├── scripts/                      # Utility scripts
│   ├── build_tasks.py           # Generate task datasets
│   ├── build_sft_dataset.py     # Build SFT training data
│   ├── build_eval_dataset.py    # Build small graph eval dataset
│   ├── build_eval_dataset_large.py  # Build large graph eval dataset
│   ├── generate_graph.py       # Generate synthetic graphs
│   ├── test_model_interactive.py  # Interactive CLI testing
│   └── compare_raw_vs_tool.py  # Comparison analysis
├── notebooks/
│   └── demo.ipynb               # Interactive Jupyter notebook
├── data/                        # Data directory
│   ├── *.edgelist              # Graph edge lists
│   ├── tasks.jsonl             # Training tasks
│   ├── sft_traces.jsonl        # SFT training data
│   ├── eval_tasks.jsonl        # Small graph evaluation
│   └── eval_tasks_large.jsonl  # Large graph evaluation
├── streamlit_test_model.py     # Streamlit web app
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 💻 Usage

### CLI Demos

#### Basic Rule-Based Agent
```bash
# Shortest path
python demo.py shortest_path --graph ego-facebook-small --src 0 --dst 9

# Diameter
python demo.py diameter --graph ego-facebook-medium

# Connected components
python demo.py components --graph ca-grqc-small
```

#### Advanced LLM Agent
```bash
# Using stub backend (deterministic, no model download)
python advanced_demo.py shortest_path --graph ego-facebook-medium --src 0 --dst 14 --backend stub

# Using TinyLlama 1.1B
python advanced_demo.py shortest_path --graph ego-facebook-medium --src 0 --dst 14 --backend tiny-llama

# Using fine-tuned checkpoint
python advanced_demo.py shortest_path --graph ego-facebook-medium --src 0 --dst 14 --backend tiny-llama --checkpoint checkpoints/sft_v2
```

#### Run Experiment (Compare Rule-Based vs LLM)
```bash
python -m src.run_experiment shortest_path --graph ego-facebook-medium --src 0 --dst 14 --backend stub --out results.json
```

### Interactive Streamlit App

Launch the web interface:
```bash
streamlit run streamlit_test_model.py
```

Features:
- **Model Selection**: Choose from multiple open-source models
- **Task Configuration**: Select task type, graph, and parameters
- **Side-by-Side Comparison**: Tool-based vs raw LLM results
- **Detailed Metrics**: View accuracy, tool call statistics, and traces
- **Interactive Exploration**: Test different configurations in real-time

### Jupyter Notebook

Open and run the interactive notebook:
```bash
jupyter notebook notebooks/demo.ipynb
```

The notebook includes:
- Graph visualization
- Interactive task execution
- Model comparison examples
- Visualization of tool call traces

## 🎓 Training Pipeline

### 1. Generate Training Tasks

Create ground-truth tasks for training:
```bash
python scripts/build_tasks.py --per-graph 200 --out data/tasks.jsonl
```

This generates tasks with:
- Shortest path, diameter, and components tasks
- Ground truth labels
- Multiple graphs (ego-facebook-small, ego-facebook-medium, ca-grqc-small, soc-advogato-small)

### 2. Build SFT Dataset

Convert tasks to supervised fine-tuning traces:
```bash
python scripts/build_sft_dataset.py --tasks data/tasks.jsonl --out data/sft_traces.jsonl
```

This creates training data with:
- Tool-call traces from rule-based agent
- Chain-of-thought reasoning examples
- TOOL_CALL and FINAL_ANSWER format examples

### 3. Supervised Fine-Tuning (SFT)

Train the model on tool-use traces:
```bash
python -m src.train_sft \
    --train-path data/sft_traces.jsonl \
    --output-dir checkpoints/sft_v2 \
    --epochs 3 \
    --lr 2e-5 \
    --batch 2 \
    --grad-accum 4 \
    --mps
```

Parameters:
- `--epochs`: Number of training epochs
- `--lr`: Learning rate
- `--batch`: Batch size
- `--grad-accum`: Gradient accumulation steps
- `--mps`: Use Apple Silicon MPS (or `--cuda` for CUDA)

### 4. Reinforcement Learning (RLVR) - Optional

Train with RL using efficiency penalty:
```bash
python -m src.train_rl \
    --sft-checkpoint checkpoints/sft_v2 \
    --tasks-path data/tasks.jsonl \
    --output-dir checkpoints/rlvr \
    --epsilon-tool 0.01 \
    --mps
```

## 📊 Evaluation Pipeline

### Standard Evaluation

Evaluate models on the evaluation dataset:
```bash
python -m src.eval_pipeline \
    --tasks data/eval_tasks.jsonl \
    --sft checkpoints/sft_v3 \
    --raw-llm \
    --limit 30 \
    --out results.json
```

Options:
- `--tasks`: Path to evaluation dataset
- `--sft`: Path to SFT checkpoint (or `--sft ''` to skip)
- `--rlvr`: Path to RLVR checkpoint (optional)
- `--raw-llm`: Also evaluate raw LLM (without tools)
- `--limit`: Number of samples to evaluate
- `--balanced`: Ensure balanced sampling across task types
- `--out`: Output JSON file

### Multi-Model Evaluation

Compare multiple models:
```bash
python -m src.eval_multi_model \
    --tasks data/eval_tasks.jsonl \
    --models small \
    --tool-based \
    --raw-llm \
    --balanced \
    --limit 30 \
    --out results_multi.json
```

Model sets:
- `small`: TinyLlama-1.1B, Qwen2-0.5B, Qwen2-1.5B
- `medium`: TinyLlama-1.1B, Qwen2-1.5B, Phi-2, Gemma-2B
- `qwen-only`: All Qwen models
- `mistral-only`: Mistral-7B
- `all`: All available models

Or specify models directly:
```bash
python -m src.eval_multi_model \
    --tasks data/eval_tasks.jsonl \
    --models tinyllama-1.1b,qwen-1.5b \
    --tool-based \
    --out results_custom.json
```

### Quick Evaluation Scripts

Use helper scripts for common evaluations:
```bash
# Standard evaluation (all tasks, balanced)
./scripts/eval_all_tasks.sh data/eval_tasks.jsonl 30 results_all_tasks.json

# Multi-model evaluation
./scripts/eval_multi_model_all_tasks.sh data/eval_tasks.jsonl small 30 results_multi_all.json
```

### Analysis and Comparison

Compare raw LLM vs tool-based approaches:
```bash
python scripts/compare_raw_vs_tool.py --results results.json
```

Analyze multi-model results:
```bash
python scripts/analyze_multi_model.py --results results_multi.json
```

## 📦 Datasets

### Training Datasets

**Task Generation Dataset** (`data/tasks.jsonl`):
- Generated with seed 0 (training seed)
- ~800 samples (200 per graph)
- Task types: shortest_path, diameter, components
- Used to create SFT training traces

**SFT Training Dataset** (`data/sft_traces.jsonl`):
- Converted from `tasks.jsonl` using rule-based agent
- Contains tool-call traces with CoT reasoning
- Format: Chat messages (system/user/assistant)

### Evaluation Datasets

**Small Graph Evaluation** (`data/eval_tasks.jsonl`):
- 270 samples across 4 small graphs
- Task distribution:
  - 190 shortest path tasks (diverse path lengths 1-6)
  - 40 diameter tasks
  - 40 connected components tasks
- Generated with seed 9999 (different from training)
- No duplicate node pairs
- Graphs: ego-facebook-small, ego-facebook-medium, ca-grqc-small, soc-advogato-small

**Large Graph Evaluation** (`data/eval_tasks_large.jsonl`):
- 224 samples across 4 large graphs
- Graph sizes: 2,000 to 20,000 nodes
- Task distribution:
  - 200 shortest path tasks
  - 12 diameter tasks
  - 12 components tasks
- Tests scalability beyond context window limits
- Graphs: gnp-2k, gnp-5k, gnp-10k, gnp-20k

### Generating Datasets

```bash
# Generate training tasks
python scripts/build_tasks.py --per-graph 200 --out data/tasks.jsonl

# Generate SFT training data
python scripts/build_sft_dataset.py --tasks data/tasks.jsonl --out data/sft_traces.jsonl

# Generate small graph evaluation dataset
python scripts/build_eval_dataset.py --out data/eval_tasks.jsonl

# Generate large graph evaluation dataset
python scripts/build_eval_dataset_large.py --out data/eval_tasks_large.jsonl
```

For detailed dataset information, see [DATASETS_USED.md](DATASETS_USED.md).

## 🤖 Supported Models

The project supports multiple open-source LLMs through the model registry:

### TinyLlama
- **tinyllama-1.1b**: TinyLlama-1.1B-Chat-v1.0 (baseline, efficient)

### Qwen Models
- **qwen-0.5b**: Qwen2-0.5B-Instruct
- **qwen-1.5b**: Qwen2-1.5B-Instruct
- **qwen-7b**: Qwen2-7B-Instruct

### Mistral Models
- **mistral-7b**: Mistral-7B-Instruct-v0.2
- **mistral-8x7b**: Mixtral-8x7B-Instruct-v0.1

### Other Models
- **phi-2**: Microsoft Phi-2 (2.7B)
- **gemma-2b**: Google Gemma-2B-IT

Models are automatically downloaded from HuggingFace on first use. See `src/models/model_registry.py` for the complete list and configuration.

## 🎯 Graph Tasks

The system supports three graph reasoning tasks:

### 1. Shortest Path
Find the shortest path between two nodes in a graph.

**Example**:
```bash
python demo.py shortest_path --graph ego-facebook-small --src 0 --dst 9
```

**Evaluation Metric**: Path length match (exact match with ground truth)

### 2. Diameter Estimation
Estimate the diameter of a graph (longest shortest path).

**Example**:
```bash
python demo.py diameter --graph ego-facebook-medium
```

**Evaluation Metric**: Diameter value match (or largest connected component if disconnected)

### 3. Connected Components
Count the number of connected components in a graph.

**Example**:
```bash
python demo.py components --graph ca-grqc-small
```

**Evaluation Metric**: Component count match

## 🏗️ Architecture

### System Components

```
┌─────────────────┐
│   User Query    │
│  (Task Prompt)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  ReAct Agent    │ ◄─── LLM Backend
│  (agent_llm.py) │      - TinyLlama, Qwen, etc.
│                 │      - Stub (deterministic)
└────────┬────────┘
         │
         │ TOOL_CALL: {"action": "...", "args": {...}}
         ▼
┌─────────────────┐
│  Graph          │
│  Traversal      │ ◄─── NetworkX Backend
│  Tool (GTT)     │      - Executes operations
└────────┬────────┘      - Returns results
         │
         ▼
┌─────────────────┐
│  Graph Data     │
│  (NetworkX)     │
└─────────────────┘
```

### ReAct Loop

1. **User Query**: "Find shortest path between node 0 and node 9"
2. **LLM Generates Tool Call**: `TOOL_CALL: {"action": "shortest_path", "args": {"source": 0, "target": 9}}`
3. **Tool Executes**: Returns `{"path": [0, 2, 8, 9], "length": 3}`
4. **LLM Generates Final Answer**: `FINAL_ANSWER: {"path": [0, 2, 8, 9], "length": 3}`
5. **Evaluation**: Compare with ground truth

### Graph Traversal Tool (GTT) API

Available operations:
- `get_neighbors(node)`: Get adjacent nodes
- `check_connectivity(node_a, node_b)`: Check if path exists
- `shortest_path(source, target)`: Find shortest path
- `graph_diameter()`: Compute graph diameter
- `connected_components()`: Count connected components
- `run_bfs(start_node, depth)`: Breadth-first search

## 🔧 Development

### Adding New Models

To add a new model to the registry, edit `src/models/model_registry.py`:

```python
AVAILABLE_MODELS["new-model"] = ModelSpec(
    name="New Model Name",
    model_id="huggingface/model-id",
    description="Model description",
    size="7B",
    family="ModelFamily",
)
```

### Adding New Graphs

1. Add graph edge list to `data/` directory
2. Register in `src/data/graphs.py`:

```python
GRAPH_SPECS["new-graph"] = GraphSpec(
    path="data/new_graph.edgelist",
    description="Graph description",
)
```

### Adding New Tasks

1. Implement task logic in `src/gtt/tool.py`
2. Add evaluation metric in `src/eval.py`
3. Update agent prompts in `src/agent_llm.py`
4. Add task generation in `scripts/build_tasks.py`

### Running Tests

```bash
# Check MPS availability
python scripts/check_mps.py

# Run interactive test
python scripts/test_model_interactive.py
```

## 🤝 Contributing

This is a research prototype. For questions or issues:

1. Check existing documentation files
2. Review code comments and docstrings
3. Test with stub backend first (no model download required)
4. Use interactive tools (Streamlit, Jupyter) for debugging

## 📝 License

This project is part of an academic research assignment. See the assignment PDF (`NLP_2025_project_assignment___Group_1.pdf`) for details.

## 🙏 Acknowledgments

- NetworkX for graph algorithms
- HuggingFace Transformers for LLM support
- SNAP datasets for graph data
- Streamlit for interactive UI

---

**Note**: This is a prototype system designed for research and evaluation. For production use, additional error handling, optimization, and security measures would be required.
