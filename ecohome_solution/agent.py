"""
EcoHome Energy Advisor agent, built as an explicit LangGraph state graph.

Graph:

    START ──► agent ──(tool calls?)──► tools ──┐
                │                               │
                │ no tool calls / limit hit     │
                ▼                               │
               END ◄────────────────────────────┘ (back to agent)
"""
import os
from datetime import datetime, timedelta
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import TOOL_KIT

load_dotenv()


# ---------------------------------------------------------------------------
# Graph schema
# ---------------------------------------------------------------------------
class EnergyAdvisorState(TypedDict):
    """State that flows through the graph."""
    messages: Annotated[List[BaseMessage], add_messages]  # conversation + tool calls/results
    context: Optional[str]                                # user context (location, preferences...)
    iterations: int                                       # number of LLM (agent node) calls so far


class Agent:
    def __init__(self, instructions: str, model: str = "gpt-4o-mini",
                 temperature: float = 0.0, max_iterations: int = 8):
        """
        Args:
            instructions (str): System prompt for the Energy Advisor.
            model (str): OpenAI chat model name.
            temperature (float): Sampling temperature (0 = deterministic answers).
            max_iterations (int): Max agent→tools round trips before forcing a final answer.
        """
        if not instructions or not instructions.strip():
            raise ValueError("Agent instructions (system prompt) must not be empty.")

        self.instructions = instructions
        self.model_name = model
        self.max_iterations = max_iterations
        self.tools = TOOL_KIT

        # Initialize the LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url="https://openai.vocareum.com/v1",
            api_key=os.getenv("VOCAREUM_API_KEY"),
            max_retries=3,   # retry transient API / rate-limit errors
            timeout=60,
        )
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Context awareness
    # ------------------------------------------------------------------
    def _build_system_prompt(self, context: Optional[str]) -> str:
        """Instructions + dynamic context. Relative dates ("tomorrow",
        "Wednesday") can only be resolved if the model knows today's date."""
        now = datetime.now()
        # days=N tells the model how far the forecast must reach to include that day (max 7)
        upcoming = "\n".join(
            f"  - {(now + timedelta(days=i)).strftime('%A %Y-%m-%d')}"
            + (" (today)" if i == 0 else " (tomorrow)" if i == 1 else "")
            + f": get_weather_forecast days={i + 1}"
            for i in range(7)
        )
        # Weekends have no peak period, so yearly estimates need a weekday's prices
        next_weekday = next(d for d in (now + timedelta(days=i) for i in range(1, 4)) if d.weekday() < 5)
        season = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                  6: "summer", 7: "summer", 8: "summer"}.get(now.month, "autumn")
        history_start = (now - timedelta(days=30)).strftime("%Y-%m-%d")
        return (
            f"{self.instructions.strip()}\n\n"
            "## RUNTIME CONTEXT\n"
            f"- Current date and time: {now.strftime('%A %Y-%m-%d %H:%M')}\n"
            f"- Season (northern hemisphere): {season}\n"
            f"- Upcoming dates, with the forecast length needed to cover each one:\n{upcoming}\n"
            f"- Typical weekday for yearly or general savings estimates: {next_weekday.strftime('%Y-%m-%d')}\n"
            f"- Historical usage and solar data is available from {history_start} "
            f"to {now.strftime('%Y-%m-%d')}.\n"
            f"- User context: {context.strip() if context else 'none provided'}\n"
        )

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------
    def _agent_node(self, state: EnergyAdvisorState) -> Dict[str, Any]:
        """Call the LLM. It either requests tools or writes the final answer."""
        iterations = state.get("iterations", 0)
        system = SystemMessage(content=self._build_system_prompt(state.get("context")))
        messages = [system] + list(state["messages"])

        try:
            if iterations >= self.max_iterations:
                # Safety valve: stop calling tools, answer with what we have
                messages.append(SystemMessage(content=(
                    "Tool call limit reached. Do not call any more tools. Write the best "
                    "final recommendation possible from the data already gathered and "
                    "mention any information you could not retrieve."
                )))
                response = self.llm.invoke(messages)
            else:
                response = self.llm_with_tools.invoke(messages)
        except Exception as e:
            response = AIMessage(content=(
                "I'm sorry, I couldn't complete your energy analysis because the language "
                f"model service returned an error ({type(e).__name__}: {e}). Please try again shortly."
            ))

        return {"messages": [response], "iterations": iterations + 1}

    @staticmethod
    def _route_after_agent(state: EnergyAdvisorState) -> str:
        """Conditional edge: go to tools if the LLM asked for them, else finish."""
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return END

    def _build_graph(self):
        builder = StateGraph(EnergyAdvisorState)

        # Nodes
        builder.add_node("agent", self._agent_node)
        # handle_tool_errors=True turns tool exceptions into ToolMessages the LLM can
        # read and recover from, instead of crashing the whole run
        builder.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))

        # Edges
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", self._route_after_agent, {"tools": "tools", END: END})
        builder.add_edge("tools", "agent")

        return builder.compile(name="energy_advisor")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def invoke(self, question: str, context: str = None) -> Dict[str, Any]:
        """
        Ask the Energy Advisor a question about energy optimization.

        Args:
            question (str): The user's question about energy optimization
            context (str): Extra user context, e.g. "Location: San Francisco, CA"

        Returns:
            Dict[str, Any]: Final graph state. `response["messages"][-1].content`
            is the advisor's answer; the other messages show every tool call.
        """
        if not question or not question.strip():
            return {"messages": [AIMessage(content="Please ask a question about your home energy use.")],
                    "context": context, "iterations": 0, "error": "empty_question"}

        initial_state: EnergyAdvisorState = {
            "messages": [HumanMessage(content=question.strip())],
            "context": context,
            "iterations": 0,
        }
        # Each agent→tools round trip uses 2 steps; leave headroom for the forced final answer
        config = {"recursion_limit": 2 * self.max_iterations + 5}

        try:
            return self.graph.invoke(initial_state, config=config)
        except GraphRecursionError:
            return {**initial_state, "messages": initial_state["messages"] + [AIMessage(content=(
                "I couldn't finish the analysis within the allowed number of steps. "
                "Please try a more specific question."))], "error": "recursion_limit"}
        except Exception as e:
            return {**initial_state, "messages": initial_state["messages"] + [AIMessage(content=(
                f"An unexpected error occurred while processing your request: {e}"))],
                "error": str(e)}

    def get_agent_tools(self):
        """Get list of available tools for the Energy Advisor"""
        return [t.name for t in self.tools]
