"""
Research Agent Pro - HITL-Powered Agentic AI
============================================
Human-in-the-Loop research agent using LangGraph + Ollama
Default model: qwen2.5:3b  (local, no internet key needed)
"""
import sqlite3
import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

# ── Agent State ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ── Tools ────────────────────────────────────────────────────────────────────

def build_tools():
    """Build the list of tools available to the agent."""
    search = DuckDuckGoSearchRun(name="web_search")
    search.description = "Search the web for current information. Input: search query string."

    wiki_api = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
    wiki = WikipediaQueryRun(api_wrapper=wiki_api, name="wikipedia")
    wiki.description = "Search Wikipedia for factual information. Input: topic or question."

    arxiv = ArxivQueryRun(name="arxiv")
    arxiv.description = "Search academic papers on Arxiv. Input: research topic or paper title."

    return [search, wiki, arxiv]


# ── HITL Middleware ───────────────────────────────────────────────────────────

def hitl_tool_node(tools: list):
    """
    Wraps the standard ToolNode with HITL approval logic.
    Intercepts every tool call, shows it to the human, and
    waits for approve / edit / reject before executing.
    """
    tool_executor = ToolNode(tools)

    def run(state: AgentState):
        last_msg = state["messages"][-1]

        # Only intercept if there are tool calls
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return state

        approved_tool_calls = []
        skipped_messages = []

        for tc in last_msg.tool_calls:
            # ── INTERRUPT: pause and show tool call to human ──────────────
            decision = interrupt({
                "tool_name": tc["name"],
                "tool_args": tc["args"],
                "message": f"\n{'='*60}\n"
                           f"  HITL APPROVAL REQUIRED\n"
                           f"{'='*60}\n"
                           f"  Tool  : {tc['name']}\n"
                           f"  Args  : {json.dumps(tc['args'], indent=2)}\n"
                           f"{'='*60}\n"
                           f"  Options:\n"
                           f"    [A] Approve — run as-is\n"
                           f"    [E] Edit    — modify arguments\n"
                           f"    [R] Reject  — skip this tool call\n"
            })

            choice = decision.get("choice", "A").strip().upper()

            if choice == "R":
                # Reject: add a fake ToolMessage explaining why
                reason = decision.get("reason", "Rejected by user.")
                skipped_messages.append(
                    ToolMessage(
                        content=f"[REJECTED] Tool '{tc['name']}' was not executed. Reason: {reason}",
                        tool_call_id=tc["id"],
                    )
                )
                print(f"\n  ✗ Rejected: {tc['name']}")

            elif choice == "E":
                # Edit: user provides new args
                new_args = decision.get("new_args", tc["args"])
                if isinstance(new_args, str):
                    try:
                        new_args = json.loads(new_args)
                    except Exception:
                        new_args = {"query": new_args}
                approved_tool_calls.append({**tc, "args": new_args})
                print(f"\n  ✎ Edited: {tc['name']} → {new_args}")

            else:
                # Approve (default)
                approved_tool_calls.append(tc)
                print(f"\n  ✓ Approved: {tc['name']}")

        # Build response messages
        result_messages = list(skipped_messages)

        if approved_tool_calls:
            # Rebuild the AIMessage with only approved tool calls
            approved_ai_msg = AIMessage(
                content=last_msg.content,
                tool_calls=approved_tool_calls,
            )
            # Replace last message and run tool executor
            modified_state = {**state, "messages": state["messages"][:-1] + [approved_ai_msg]}
            tool_result = tool_executor.invoke(modified_state)
            result_messages.extend(tool_result["messages"])

        return {"messages": result_messages}

    return run


# ── Graph Nodes ───────────────────────────────────────────────────────────────

def make_agent_node(llm_with_tools):
    """LLM reasoning node — calls the model and decides next action."""
    def agent_node(state: AgentState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    return agent_node


def should_continue(state: AgentState):
    """Router: go to tools if there are tool calls, else finish."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END
# ── Graph Builder ─────────────────────────────────────────────────────────────

# Keep the SQLite connection open at module level so SqliteSaver stays alive
_sqlite_conn = sqlite3.connect("checkpoints.db", check_same_thread=False)


def build_graph(model_name: str = "qwen2.5:3b"):
    """Assemble the LangGraph with HITL middleware and SqliteSaver checkpoint."""
    tools = build_tools()

    llm = ChatOllama(model=model_name, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    graph = StateGraph(AgentState)

    # Nodes
    graph.add_node("agent", make_agent_node(llm_with_tools))
    graph.add_node("tools", hitl_tool_node(tools))

    # Edges
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    # SqliteSaver with persistent connection — creates checkpoints.db in project folder
    memory = SqliteSaver(_sqlite_conn)
    compiled = graph.compile(checkpointer=memory, interrupt_before=["tools"])

    return compiled