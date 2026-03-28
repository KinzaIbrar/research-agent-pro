"""
Research Agent Pro — CLI Entry Point
=====================================
Run with:  uv run main.py
"""

import sys
import json
import uuid
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from agent import build_graph

# ── ANSI colour helpers ───────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[96m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
GREY   = "\033[90m"
BLUE   = "\033[94m"
PURPLE = "\033[95m"

def banner():
    print(f"""
{CYAN}{BOLD}╔══════════════════════════════════════════════════════════╗
║         Research Agent Pro  —  HITL-Powered AI           ║
║   Tools: DuckDuckGo · Arxiv · Wikipedia   |  LLM: Ollama ║
╚══════════════════════════════════════════════════════════╝{RESET}
""")

def print_separator(char="─", width=60, colour=GREY):
    print(f"{colour}{char * width}{RESET}")

def hitl_prompt(interrupt_data: dict) -> dict:
    """
    Display the HITL gate to the user and collect their decision.
    Returns a dict that will be passed back to the graph via Command(resume=...).
    """
    print(f"\n{YELLOW}{BOLD}{'═'*60}")
    print(f"  ⚡  HITL APPROVAL GATE")
    print(f"{'═'*60}{RESET}")
    print(f"  {BOLD}Tool  :{RESET} {CYAN}{interrupt_data['tool_name']}{RESET}")
    print(f"  {BOLD}Args  :{RESET}")
    for k, v in interrupt_data['tool_args'].items():
        print(f"           {GREY}{k}{RESET}: {v}")
    print(f"{YELLOW}{'─'*60}{RESET}")
    print(f"  {GREEN}[A]{RESET} Approve  — run as-is")
    print(f"  {BLUE}[E]{RESET} Edit     — modify the arguments")
    print(f"  {RED}[R]{RESET} Reject   — skip this tool call")
    print(f"{YELLOW}{'─'*60}{RESET}")

    while True:
        choice = input(f"  Your choice {GREY}(A/E/R){RESET} → ").strip().upper()
        if choice in ("A", "E", "R", ""):
            choice = choice or "A"
            break
        print(f"  {RED}Invalid. Please enter A, E, or R.{RESET}")

    if choice == "A":
        print(f"  {GREEN}✓ Approved!{RESET}")
        return {"choice": "A"}

    elif choice == "E":
        print(f"\n  {BLUE}Current args:{RESET} {json.dumps(interrupt_data['tool_args'])}")
        print(f"  Enter new query/argument (or paste full JSON):")
        new_input = input(f"  → ").strip()
        # Try to parse as JSON, else treat as plain string query
        try:
            new_args = json.loads(new_input)
        except Exception:
            # Guess the main key from current args
            key = list(interrupt_data['tool_args'].keys())[0] if interrupt_data['tool_args'] else "query"
            new_args = {key: new_input}
        print(f"  {BLUE}✎ Edited args: {new_args}{RESET}")
        return {"choice": "E", "new_args": new_args}

    else:  # R
        reason = input(f"  Reason for rejection (optional): ").strip()
        reason = reason or "User rejected."
        print(f"  {RED}✗ Rejected.{RESET}")
        return {"choice": "R", "reason": reason}


def stream_agent(graph, query: str, thread_id: str):
    """
    Drive the graph with streaming output, handling HITL interrupts.
    """
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(content=query)]}

    print(f"\n{PURPLE}{BOLD}Agent thinking...{RESET}\n")
    print_separator()

    # ── First run (may hit an interrupt) ─────────────────────────────────────
    events = graph.stream(inputs, config, stream_mode="values")

    while True:
        interrupted = False

        for event in events:
            msgs = event.get("messages", [])
            if not msgs:
                continue
            last = msgs[-1]

            # Stream AI text tokens
            if hasattr(last, "content") and last.content and not getattr(last, "tool_calls", None):
                from langchain_core.messages import AIMessage
                if isinstance(last, AIMessage):
                    print(f"\n{GREEN}{BOLD}Agent:{RESET} {last.content}")

        # Check if we're interrupted (pending tool calls waiting for approval)
        state = graph.get_state(config)

        if state.next and "tools" in state.next:
            # Extract the interrupt data from the last AIMessage
            last_msg = state.values["messages"][-1]
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    interrupt_payload = {
                        "tool_name": tc["name"],
                        "tool_args": tc["args"],
                    }
                    decision = hitl_prompt(interrupt_payload)

                    print(f"\n{PURPLE}Resuming agent...{RESET}\n")
                    print_separator()

                    # Resume the graph with the human's decision
                    events = graph.stream(
                        Command(resume=decision),
                        config,
                        stream_mode="values",
                    )
                    interrupted = True
                    break
        else:
            # Graph finished
            break

        if not interrupted:
            break

    # ── Final answer ──────────────────────────────────────────────────────────
    final_state = graph.get_state(config)
    final_msgs = final_state.values.get("messages", [])

    from langchain_core.messages import AIMessage
    for msg in reversed(final_msgs):
        if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            print(f"\n{GREEN}{BOLD}╔══ Final Answer ══╗{RESET}")
            print(f"{msg.content}")
            print(f"{GREEN}{BOLD}╚══════════════════╝{RESET}\n")
            break


def main():
    banner()

    # ── Model selection ───────────────────────────────────────────────────────
    print(f"  {BOLD}Your installed Ollama models:{RESET}")
    print(f"  {GREEN}• qwen2.5:3b    ← RECOMMENDED (local, fast, works great){RESET}")
    print(f"  {GREY}• qwen3.5:cloud  (needs internet / Alibaba key){RESET}")
    print(f"  {GREY}• minimax-m2.5:cloud (needs internet / Minimax key){RESET}")
    print(f"\n  {YELLOW}Tip: Press Enter to use qwen2.5:3b (best local option){RESET}")
    model_input = input(f"\n  Enter model name {GREY}[press Enter for qwen2.5:3b]{RESET}: ").strip()
    model_name = model_input or "qwen2.5:3b"

    print(f"\n  {GREEN}✓ Loading graph with model: {BOLD}{model_name}{RESET}")

    try:
        graph = build_graph(model_name=model_name)
    except Exception as e:
        print(f"\n  {RED}✗ Failed to build graph: {e}{RESET}")
        print(f"  {YELLOW}Make sure Ollama is running: ollama serve{RESET}")
        print(f"  {YELLOW}Your local model is:         qwen2.5:3b{RESET}")
        print(f"  {YELLOW}Verify it is listed:         ollama list{RESET}")
        sys.exit(1)

    print(f"\n  {GREEN}✓ Agent ready!{RESET}")
    print(f"  {GREY}Type your research question below. Type 'exit' to quit.{RESET}\n")
    print_separator("═")

    # ── Main REPL ─────────────────────────────────────────────────────────────
    while True:
        try:
            query = input(f"\n{CYAN}{BOLD}You:{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n{GREY}Goodbye!{RESET}\n")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print(f"\n{GREY}Goodbye!{RESET}\n")
            break

        # Each query gets its own thread (fresh conversation)
        thread_id = str(uuid.uuid4())

        try:
            stream_agent(graph, query, thread_id)
        except KeyboardInterrupt:
            print(f"\n{YELLOW}  Interrupted. Starting fresh.{RESET}")
        except Exception as e:
            print(f"\n{RED}  Error: {e}{RESET}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
