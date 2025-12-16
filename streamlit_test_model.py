#!/usr/bin/env python3
"""
Streamlit app for interactive model testing on graph reasoning tasks.

This wraps the same functionality as `scripts/test_model_interactive.py`
into a simple web UI so you can:
- pick a model
- choose a graph task and graph
- (for shortest path) choose source/target nodes
- run both tool-based and raw LLM evaluations and inspect results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

# Make project root importable (so we can import from `src`)
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.graphs import GRAPH_SPECS, load_graph  # type: ignore
from src.eval_multi_model import evaluate_model_with_tools, evaluate_model_raw  # type: ignore
from src.models.model_registry import AVAILABLE_MODELS, list_available_models  # type: ignore


# ---- Helper functions (mirroring scripts/test_model_interactive.py) ----


def get_task_prompt(task_type: str, graph_id: str, source: Optional[int] = None, target: Optional[int] = None) -> str:
    """Generate task prompt."""
    if task_type == "shortest_path":
        return f"Find the shortest path between node {source} and node {target} in graph '{graph_id}'."
    elif task_type == "diameter":
        return f"Estimate the diameter of graph '{graph_id}'."
    elif task_type == "components":
        return f"Report the connected components of graph '{graph_id}'."
    return ""


def create_sample(
    task_type: str,
    graph_id: str,
    source: Optional[int] = None,
    target: Optional[int] = None,
) -> Dict[str, Any]:
    """Create a sample dict for evaluation."""
    return {
        "task": task_type,
        "graph_id": graph_id,
        "source": source,
        "target": target,
        "prompt": get_task_prompt(task_type, graph_id, source, target),
    }


def format_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten common metric fields into a simple dict for display."""
    flat: Dict[str, Any] = {}

    if "exact_match" in metrics:
        flat["Exact Match"] = bool(metrics["exact_match"])

    # Task specific
    if {"pred_length", "true_length"}.issubset(metrics.keys()):
        flat["Predicted Length"] = metrics["pred_length"]
        flat["True Length"] = metrics["true_length"]
        if "abs_error" in metrics:
            flat["Abs Error"] = metrics["abs_error"]
    if {"pred_diameter", "true_diameter"}.issubset(metrics.keys()):
        flat["Predicted Diameter"] = metrics["pred_diameter"]
        flat["True Diameter"] = metrics["true_diameter"]
    if {"pred_count", "true_count"}.issubset(metrics.keys()):
        flat["Predicted Count"] = metrics["pred_count"]
        flat["True Count"] = metrics["true_count"]

    return flat


def render_result(title: str, result: Dict[str, Any], show_trace: bool = True) -> None:
    """Render an evaluation result in Streamlit."""
    st.subheader(title)

    if "error" in result:
        st.error(f"Error: {result['error']}")
        return

    metrics = result.get("metrics", {}) or {}
    if metrics:
        st.markdown("**Metrics**")
        flat = format_metrics(metrics)
        for k, v in flat.items():
            st.write(f"- **{k}**: {v}")

    # Tool call stats
    if "call_stats" in result:
        stats = result["call_stats"]
        with st.expander("Tool call statistics", expanded=False):
            st.write(f"Total Calls: {stats.get('total_calls', 0)}")
            calls = stats.get("calls") or []
            if calls:
                for i, call in enumerate(calls, 1):
                    action = call.get("action", "unknown")
                    args = call.get("args", {})
                    st.write(f"{i}. **{action}**({json.dumps(args)})")

    # Completion (for raw LLM)
    if "completion" in result:
        completion: str = result["completion"]
        with st.expander("LLM completion", expanded=False):
            st.text_area("Completion", value=completion, height=200)

    # Extracted answer
    if "answer_extracted" in result:
        answer = result["answer_extracted"]
        with st.expander("Extracted answer", expanded=True):
            st.json(answer)

    # Trace (for tool-based)
    if show_trace and "trace" in result:
        trace = result["trace"]
        messages = trace.get("messages", []) if isinstance(trace, dict) else []
        if messages:
            with st.expander("Conversation trace (first few steps)", expanded=False):
                for i, msg in enumerate(messages, 1):
                    st.text(msg)
                    if i >= 6:
                        remaining = len(messages) - i
                        if remaining > 0:
                            st.write(f"... and {remaining} more messages")
                        break


# ---- Streamlit UI ----


def main() -> None:
    st.set_page_config(page_title="Graph LLM Testbench", layout="wide")
    st.title("Interactive Graph Reasoning Model Tester")
    st.write(
        "Use this page to compare **tool-based** vs **raw LLM** performance on graph tasks."
    )

    # Sidebar: model, task, graph selection
    st.sidebar.header("Configuration")

    # Models
    model_keys = list_available_models()
    model_display = [
        f"{key} · {AVAILABLE_MODELS[key].name} ({AVAILABLE_MODELS[key].size})"
        for key in model_keys
    ]
    model_choice = st.sidebar.selectbox(
        "Model",
        options=list(range(len(model_keys))),
        format_func=lambda i: model_display[i],
    )
    model_key = model_keys[model_choice]
    model_spec = AVAILABLE_MODELS[model_key]

    # Tasks
    task_options = {
        "shortest_path": "Shortest path between two nodes",
        "diameter": "Estimate graph diameter",
        "components": "Count connected components",
    }
    task_type = st.sidebar.selectbox(
        "Task type",
        options=list(task_options.keys()),
        format_func=lambda k: f"{k} · {task_options[k]}",
    )

    # Graphs
    graph_ids = list(GRAPH_SPECS.keys())
    graph_display = [
        f"{gid} · {GRAPH_SPECS[gid].description}"
        for gid in graph_ids
    ]
    graph_choice = st.sidebar.selectbox(
        "Graph",
        options=list(range(len(graph_ids))),
        format_func=lambda i: graph_display[i],
    )
    graph_id = graph_ids[graph_choice]

    # For shortest path, ask for source/target nodes
    source: Optional[int] = None
    target: Optional[int] = None
    if task_type == "shortest_path":
        st.sidebar.markdown("---")
        st.sidebar.subheader("Shortest path nodes")

        # Load graph to know valid node range
        try:
            graph = load_graph(graph_id)
            nodes = sorted(graph.nodes())
            if not nodes:
                st.sidebar.error("Graph has no nodes!")
            else:
                min_node, max_node = nodes[0], nodes[-1]
                source = int(
                    st.sidebar.number_input(
                        "Source node",
                        min_value=int(min_node),
                        max_value=int(max_node),
                        value=int(min_node),
                        step=1,
                    )
                )
                target = int(
                    st.sidebar.number_input(
                        "Target node",
                        min_value=int(min_node),
                        max_value=int(max_node),
                        value=int(max_node),
                        step=1,
                    )
                )
                if source == target:
                    st.sidebar.warning("Source and target should be different nodes.")
        except Exception as e:  # pragma: no cover - defensive UI
            st.sidebar.error(f"Failed to load graph nodes: {e}")

    st.markdown("---")

    # Show current configuration
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Model**")
        st.write(f"{model_spec.name} ({model_key})")
    with col2:
        st.markdown("**Task**")
        st.write(task_options[task_type])
    with col3:
        st.markdown("**Graph**")
        st.write(graph_id)

    # Build sample and show prompt
    if task_type == "shortest_path" and (source is None or target is None):
        st.warning("Please choose valid source and target nodes in the sidebar.")
        return

    sample = create_sample(task_type, graph_id, source, target)

    with st.expander("Task prompt", expanded=True):
        st.code(sample["prompt"], language="markdown")

    # Run button
    run_clicked = st.button("Run evaluation", type="primary")

    if not run_clicked:
        return

    # Run both evaluations
    tool_result: Dict[str, Any] = {}
    raw_result: Dict[str, Any] = {}

    with st.spinner("Running tool-based and raw LLM evaluations... this may take a while on first run."):
        try:
            tool_result = evaluate_model_with_tools(sample, model_key, max_steps=6)
        except Exception as e:  # pragma: no cover - runtime safety
            tool_result = {"error": f"Tool-based evaluation failed: {e}"}

        try:
            raw_result = evaluate_model_raw(sample, model_key)
        except Exception as e:  # pragma: no cover - runtime safety
            raw_result = {"error": f"Raw LLM evaluation failed: {e}"}

    # Show results side-by-side
    st.markdown("---")
    st.subheader("Results")

    col_left, col_right = st.columns(2)
    with col_left:
        render_result("Tool-based approach", tool_result, show_trace=True)
    with col_right:
        render_result("Raw LLM approach", raw_result, show_trace=False)

    # Summary
    tool_correct = bool(tool_result.get("metrics", {}).get("exact_match", False)) if "error" not in tool_result else False
    raw_correct = bool(raw_result.get("metrics", {}).get("exact_match", False)) if "error" not in raw_result else False

    st.markdown("---")
    st.subheader("Summary")
    st.write(f"**Model**: {model_spec.name} ({model_key})")
    st.write(f"**Task**: {task_options[task_type]}")
    st.write(f"**Graph**: {graph_id}")
    st.write(f"**Tool-based**: {'✅ Correct' if tool_correct else '❌ Incorrect or error'}")
    st.write(f"**Raw LLM**: {'✅ Correct' if raw_correct else '❌ Incorrect or error'}")


if __name__ == "__main__":  # pragma: no cover
    main()
