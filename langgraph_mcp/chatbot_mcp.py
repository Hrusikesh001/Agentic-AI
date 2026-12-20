
import asyncio
import sys
from pathlib import Path
from typing import TypedDict, Annotated

from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_mcp_adapters.client import MultiServerMCPClient


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARITH_SERVER_PATH = PROJECT_ROOT / "main.py"

load_dotenv(PROJECT_ROOT / ".env")

if not ARITH_SERVER_PATH.exists():
    raise FileNotFoundError(
        f"Arithmetic MCP server not found: {ARITH_SERVER_PATH}"
    )


# ==========================================
# 2. LOCAL LLM - OLLAMA
# ==========================================

llm = ChatOllama(
    model="llama3.2:latest",
    temperature=0,
    base_url="http://localhost:11434",
)


# ==========================================
# 3. MCP CLIENT CONFIGURATION
# ==========================================

client = MultiServerMCPClient(
    {
        # Local Arithmetic MCP Server
        "arith": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(ARITH_SERVER_PATH)],
        },

        # Remote Expense MCP Server
        "expense": {
            "transport": "streamable_http",
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
        },
    }
)


# ==========================================
# 4. GRAPH STATE
# ==========================================

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ==========================================
# 5. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are an intelligent AI assistant connected to MCP tools.

You have access to the following tools:

1. Arithmetic tools:
   - add
   - subtract
   - multiply
   - divide

2. Expense management tools:
   - add_expense
   - list_expenses
   - summarize

IMPORTANT TOOL-CALLING RULES:

1. When the user asks to view, retrieve, or list expenses,
   you MUST call the list_expenses tool.

2. When the user asks for total expenses, category-wise
   summaries, or expense analysis, use the summarize tool
   when appropriate.

3. When the user wants to add a new expense,
   call add_expense.

4. Use arithmetic tools whenever calculations are required.

5. Never invent expense records or tool results.

6. Never claim that you cannot access expense records.
   You have access through the connected MCP tools.

7. Always use actual tool results when answering.

8. If a tool fails, explain the actual failure.

DATE RULES:

- Use YYYY-MM-DD format for dates.
- If the user specifies a year, use that year.
- If the user says November without specifying a year,
  use November 2026.

RESPONSE RULES:

- Present expense records in a readable format.
- Include dates, categories, descriptions and amounts
  whenever returned by the tool.
- If no records are found, clearly say so.
- Do not fabricate missing information.
"""


# ==========================================
# 6. BUILD LANGGRAPH
# ==========================================

async def build_graph():

    # Retrieve tools from MCP servers
    print("\nConnecting to MCP servers...")

    tools = await client.get_tools()

    if not tools:
        raise RuntimeError("No MCP tools were loaded.")

    # Display available tools
    print("\n========== AVAILABLE MCP TOOLS ==========")

    for tool in tools:
        print(f"\nTool Name: {tool.name}")
        print(f"Description: {tool.description}")
        print(f"Arguments: {tool.args}")

    print("\n=========================================\n")

    # Bind MCP tools to Ollama
    llm_with_tools = llm.bind_tools(tools)

    # --------------------------------------
    # Diagnostic: Test tool calling
    # --------------------------------------

    print("\n========== TOOL CALL TEST ==========")

    test_response = await llm_with_tools.ainvoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "List all expenses from 2026-11-01 "
                    "to 2026-11-30 using the list_expenses tool."
                )
            ),
        ]
    )

    print("Tool calls:", test_response.tool_calls)
    print("Response:", test_response.content)

    if test_response.tool_calls:
        print("\nSUCCESS: LLM generated a tool call.")

        for call in test_response.tool_calls:
            print("Tool:", call["name"])
            print("Arguments:", call["args"])
    else:
        print("\nWARNING: LLM did not generate a tool call.")
        print("Check model tool-calling compatibility.")

    print("====================================\n")

    # --------------------------------------
    # Chat node
    # --------------------------------------

    async def chat_node(state: ChatState):

        messages = state["messages"]

        response = await llm_with_tools.ainvoke(messages)

        # Debug information
        if response.tool_calls:
            print("\n[LLM TOOL CALL]")
            for call in response.tool_calls:
                print("Tool:", call["name"])
                print("Arguments:", call["args"])

        return {
            "messages": [response]
        }

    # --------------------------------------
    # Tool execution node
    # --------------------------------------

    tool_node = ToolNode(tools)

    # --------------------------------------
    # Create graph
    # --------------------------------------

    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)

    graph.add_node("tools", tool_node)

    # Graph workflow
    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges(
        "chat_node",
        tools_condition,
    )

    graph.add_edge("tools", "chat_node")

    # Compile graph
    chatbot = graph.compile()

    return chatbot


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

async def main():

    print("Initializing Local Ollama LLM...")

    # Test Ollama connection
    test_response = await llm.ainvoke(
        "Reply with: Local LLM connected successfully."
    )

    print("\nOllama:", test_response.content)

    print("\nBuilding LangGraph MCP Chatbot...")

    try:
        chatbot = await build_graph()

        print("\nChatbot is ready!")

        # Test query
        query = (
            "Give me all my expenses for November "
            "from 1 November to 30 November 2026."
        )

        print(f"\nUser: {query}")

        # Invoke LangGraph
        result = await chatbot.ainvoke(
            {
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=query),
                ]
            }
        )

        # Display final response
        print("\n========== FINAL ANSWER ==========")

        final_message = result["messages"][-1]

        print(final_message.content)

        print("\n==================================")

    except Exception as e:

        print("\nCHATBOT ERROR:")
        print(f"{type(e).__name__}: {e}")

        raise


# ==========================================
# 8. ENTRY POINT
# ==========================================

if __name__ == "__main__":
    asyncio.run(main())
