"""The three demo commands and their local LangGraph workflow."""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, TypedDict


class Run(TypedDict, total=False):
    command: str
    arguments: dict[str, Any]
    result: dict[str, Any]


async def run(command: str, arguments: dict[str, Any]) -> dict[str, Any]:
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"

    from langgraph.graph import END, START, StateGraph
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "supervised_learning_agent.server"],
        env=dict(os.environ),
    )
    async def report_progress(progress: float, total: float | None, message: str | None) -> None:
        percent = round(100 * progress / total) if total else round(progress)
        print(f"[{percent:3d}%] {message or ''}".rstrip(), file=sys.stderr, flush=True)

    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()

            def call(tool: str):
                async def node(state: Run) -> Run:
                    arguments = state["arguments"]
                    if tool == "train_classifier":
                        arguments = state["result"]
                    progress_callback = report_progress if tool in {"train_classifier", "predict"} else None
                    result = await session.call_tool(tool, arguments, progress_callback=progress_callback)
                    if result.isError:
                        return {"result": {"error": "\n".join(
                            part.text for part in result.content if part.type == "text"
                        )}}
                    if result.structuredContent is not None:
                        return {"result": result.structuredContent}
                    for part in result.content:
                        if part.type == "text":
                            payload = json.loads(part.text)
                            if isinstance(payload, dict):
                                return {"result": payload}
                    return {"result": {"error": f"MCP tool {tool} returned no result."}}

                return node

            graph = StateGraph(Run)
            for tool in ("prepare_training_csv", "train_classifier", "predict", "get_metrics"):
                graph.add_node(tool, call(tool))
            graph.add_conditional_edges(
                START,
                lambda state: state["command"],
                {"create": "prepare_training_csv", "predict": "predict", "metrics": "get_metrics"},
            )
            graph.add_conditional_edges(
                "prepare_training_csv",
                lambda state: "error" in state["result"],
                {True: END, False: "train_classifier"},
            )
            for tool in ("train_classifier", "predict", "get_metrics"):
                graph.add_edge(tool, END)
            result = (await graph.compile().ainvoke(
                {"command": command, "arguments": arguments}
            ))["result"]
    if "error" in result:
        raise ValueError(result["error"])
    return result


def agent_name(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", value):
        raise argparse.ArgumentTypeError("Use lowercase letters, digits and hyphens.")
    return value


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="supervised-learning-agent")
    subcommands = cli.add_subparsers(dest="command", required=True)
    create = subcommands.add_parser("create", help="Train and evaluate a named classifier")
    create.add_argument("name", type=agent_name)
    create.add_argument("--description", required=True)
    create.add_argument("--train-csv", required=True, type=Path)
    create.add_argument("--target", required=True)
    create.add_argument("--group-column", help="Keep rows for the same entity in the same split")
    create.add_argument("--model-path", type=Path, help="Use a local TabPFN checkpoint")
    predict = subcommands.add_parser("predict", help="Score a CSV or one row")
    predict.add_argument("name", type=agent_name)
    inputs = predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--csv", type=Path)
    inputs.add_argument("--row-json", help="One row as a JSON object")
    metrics = subcommands.add_parser("metrics", help="Export held-out evaluation and latest batch metrics to CSV")
    metrics.add_argument("name", type=agent_name)
    return cli


def main() -> int:
    options = vars(parser().parse_args())
    command = options.pop("command")
    if options.get("row_json") is not None:
        try:
            options["row_json"] = json.loads(options["row_json"])
            if not isinstance(options["row_json"], dict):
                raise ValueError("Expected a JSON object.")
        except ValueError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
    arguments = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in options.items() if value is not None
    }
    try:
        if command == "create":
            print(f"[  0%] Checking training CSV for {arguments['name']}", file=sys.stderr, flush=True)
        elif command == "predict":
            print(f"[  0%] Starting prediction with {arguments['name']}", file=sys.stderr, flush=True)
        result = asyncio.run(run(command, arguments))
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if command == "metrics":
        print(result["metrics_csv"])
        return 0
    if command == "create":
        print(f"Training complete for {result['name']}.")
        return 0
    if "output_csv" in result:
        print(f"Predictions saved to {result['output_csv']}.")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
