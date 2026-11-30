
from typing import TypedDict, Literal, Any
from time import perf_counter

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

from app.tools import (
    inspect_dataset_tool,
    run_tournament_tool,
    get_experiment_history_tool,
    export_report_tool,
)
from app.evaluation import log_agent_event


# Available agent routes
class RouteDecision(BaseModel):

    route: Literal[
        "inspect_dataset",
        "run_tournament",
        "experiment_history",
        "export_report",
        "general_help"
    ] = Field(description="Select the appropriate tool.")

    reason: str = Field(
        description="Explain why this route was selected."
    )


# Shared information passed through LangGraph
class AgentState(TypedDict, total=False):

    user_request: str
    dataset_path: str
    target_column: str
    drop_columns: list[str]
    experiment_id: int
    history_limit: int

    route: str
    reason: str
    result: Any
    error: str


# Initialize local Gemma model
def get_router():

    llm = ChatOllama(
        model="gemma3:4b",
        temperature=0
    )

    return llm.with_structured_output(
        RouteDecision,
        method="json_schema"
    )


# AI Router node
def router_node(state: AgentState):

    started = perf_counter()

    prompt = f"""
You are Model Arena AI's intelligent tool router.

Your task is to understand the user's request
and select exactly ONE suitable route.

Available routes:

1. inspect_dataset
   Use for dataset inspection, columns, missing values,
   duplicates and data quality.

2. run_tournament
   Use for training ML models, model comparison,
   evaluation and model tournament.

3. experiment_history
   Use when the user asks about previous experiments.

4. export_report
   Use when the user wants a saved experiment report.

5. general_help
   Use for greetings, general questions and help.

Rules:
- Select only one route.
- Do not perform calculations yourself.
- Do not invent experiment results.
- The Python tools will perform actual operations.

User request:
{state["user_request"]}
"""

    try:
        decision = get_router().invoke(prompt)

        duration = (perf_counter() - started) * 1000

        try:
            log_agent_event(
                selected_tool="agent_router",
                status="success",
                duration_ms=duration,
                request_summary=state["user_request"]
            )
        except Exception:
            pass

        return {
            "route": decision.route,
            "reason": decision.reason,
            "error": ""
        }

    except Exception as error:

        duration = (perf_counter() - started) * 1000

        try:
            log_agent_event(
                selected_tool="agent_router",
                status="failure",
                duration_ms=duration,
                error=str(error),
                request_summary=state["user_request"]
            )
        except Exception:
            pass

        return {
            "route": "general_help",
            "reason": "Router encountered an error.",
            "error": str(error)
        }


# Safe tool execution
def execute_tool(tool, **kwargs):

    try:
        result = tool(**kwargs)

        return {
            "result": result,
            "error": ""
        }

    except Exception as error:

        return {
            "result": None,
            "error": str(error)
        }


# Dataset inspection node
def inspect_node(state: AgentState):

    if not state.get("dataset_path"):
        return {
            "error": "Please provide a dataset path."
        }

    return execute_tool(
        inspect_dataset_tool,
        file_path=state["dataset_path"],
        target_column=state.get("target_column")
    )


# ML tournament node
def tournament_node(state: AgentState):

    if not state.get("dataset_path"):
        return {
            "error": "Please provide a dataset path."
        }

    if not state.get("target_column"):
        return {
            "error": "Please provide a target column."
        }

    return execute_tool(
        run_tournament_tool,
        file_path=state["dataset_path"],
        target_column=state["target_column"],
        drop_columns=state.get("drop_columns", [])
    )


# Experiment history node
def history_node(state: AgentState):

    return execute_tool(
        get_experiment_history_tool,
        limit=state.get("history_limit", 10)
    )


# Report export node
def report_node(state: AgentState):

    if not state.get("experiment_id"):
        return {
            "error": "Please provide an experiment ID."
        }

    return execute_tool(
        export_report_tool,
        experiment_id=state["experiment_id"]
    )


# General help node
def help_node(state: AgentState):

    return {
        "result": (
            "Welcome to Model Arena AI! "
            "I can inspect datasets, run ML tournaments, "
            "compare models, retrieve experiment history "
            "and export reports."
        ),
        "error": ""
    }


# Select route
def select_route(state: AgentState):

    if state.get("error") and not state.get("route"):
        return "general_help"

    return state["route"]


# Build LangGraph workflow
builder = StateGraph(AgentState)

builder.add_node("router", router_node)

builder.add_node("inspect_dataset", inspect_node)
builder.add_node("run_tournament", tournament_node)
builder.add_node("experiment_history", history_node)
builder.add_node("export_report", report_node)
builder.add_node("general_help", help_node)

builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    select_route,
    {
        "inspect_dataset": "inspect_dataset",
        "run_tournament": "run_tournament",
        "experiment_history": "experiment_history",
        "export_report": "export_report",
        "general_help": "general_help"
    }
)

for node in [
    "inspect_dataset",
    "run_tournament",
    "experiment_history",
    "export_report",
    "general_help"
]:
    builder.add_edge(node, END)


# Compile the agent
agent_graph = builder.compile()


# Public function to run Model Arena AI
def run_agent(
    user_request: str,
    dataset_path: str | None = None,
    target_column: str | None = None,
    drop_columns: list[str] | None = None,
    experiment_id: int | None = None,
    history_limit: int = 10
) -> dict:

    if not user_request.strip():
        raise ValueError("User request cannot be empty.")

    initial_state: AgentState = {
        "user_request": user_request,
        "drop_columns": drop_columns or [],
        "history_limit": history_limit
    }

    if dataset_path:
        initial_state["dataset_path"] = dataset_path

    if target_column:
        initial_state["target_column"] = target_column

    if experiment_id is not None:
        initial_state["experiment_id"] = experiment_id

    return agent_graph.invoke(initial_state)
