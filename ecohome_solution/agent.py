"""
EcoHome Energy Advisor agent, built as an explicit LangGraph state graph.

Graph:

    START -> agent --(tool calls)--> tools --> agent
               |
               +--(draft answer)--> review --(problems found)--> agent
                                      |
                                      +--(ok / revision limit)--> END

The review node is rule-based (no LLM call). It checks that a draft is backed by tool
data, because prompt instructions alone don't stop the model from inventing sources.
"""
import os
import re
from datetime import datetime, timedelta
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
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
    revisions: int                                        # times the review node sent a draft back
    review_notes: List[str]                               # problems the review node found (for transparency)


def find_unverified_sources(text: str, retrieved_text: str) -> List[str]:
    """Return sources cited in `text` that search_energy_tips did not return."""
    retrieved = set(re.findall(r"tip_[a-z_]+", retrieved_text))
    cited = set(re.findall(r"tip_[a-z_]+", text.lower()))
    invented = set(re.findall(r"[(\[](?:sources?:\s*)?(EcoHome [^)\]\n]+)", text, re.I))
    return sorted((cited - retrieved) | invented)


class Agent:
    def __init__(self, instructions: str, model: str = "gpt-4o-mini",
                 temperature: float = 0.0, max_iterations: int = 10,
                 max_revisions: int = 2):
        """
        Args:
            instructions (str): System prompt for the Energy Advisor.
            model (str): OpenAI chat model name.
            temperature (float): Sampling temperature (0 = deterministic answers).
            max_iterations (int): Max agent→tools round trips before forcing a final answer.
            max_revisions (int): Max times the review step may send a draft back.
        """
        if not instructions or not instructions.strip():
            raise ValueError("Agent instructions (system prompt) must not be empty.")

        self.instructions = instructions
        self.model_name = model
        self.max_iterations = max_iterations
        self.max_revisions = max_revisions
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
    def _find_problems(state: EnergyAdvisorState) -> List[str]:
        """Rule-based checks that the draft answer is backed by tool results."""
        text = state["messages"][-1].content or ""
        lower = text.lower()
        tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
        used = {m.name for m in tool_messages}
        problems = []

        tips_text = " ".join(m.content for m in tool_messages if m.name == "search_energy_tips")
        unverified = find_unverified_sources(text, tips_text)
        if unverified:
            problems.append(
                f"These cited sources were not returned by search_energy_tips: {', '.join(unverified)}. "
                "Call search_energy_tips about the topic if you haven't yet, then cite only file names it returns.")
        elif "extra tips" in lower and "search_energy_tips" not in used:
            problems.append("Tips were given without searching the knowledge base. Call search_energy_tips first "
                            "and take the tips from its results.")

        savings = lower.split("estimated savings", 1)[-1].split("extra tips", 1)[0] if "estimated savings" in lower else ""
        if re.search(r"\$\s?\d", savings) and "calculate_energy_savings" not in used:
            problems.append("The $ savings were not calculated with a tool. Get the real rates from "
                            "get_electricity_prices and call calculate_energy_savings, then use its results.")

        clock_time = r"\d{1,2}:\d{2}|\d{1,2}\s*(?:am|pm)"
        names_hours = any("off-peak" in line and re.search(clock_time, line) for line in lower.splitlines())
        if names_hours and not used & {"get_electricity_prices", "search_energy_tips"}:
            problems.append("Off-peak hours were stated without checking prices. Call get_electricity_prices and "
                            "use its period_hours.")
        return problems

    def _review_node(self, state: EnergyAdvisorState) -> Dict[str, Any]:
        """Check the draft. Send it back with feedback, or accept it (removing any unverified citation)."""
        problems = self._find_problems(state)
        notes = state.get("review_notes", []) + problems
        revisions = state.get("revisions", 0)
        if not problems:
            return {"review_notes": notes}

        # Leave room for a tool call plus the rewritten answer
        if revisions < self.max_revisions and state["iterations"] <= self.max_iterations - 2:
            feedback = SystemMessage(content=(
                "REVIEW: the draft answer has these problems:\n- " + "\n- ".join(problems) +
                "\nFix them by calling the tools you need, then write the complete answer again in the "
                "RESPONSE FORMAT. Do not mention this review."))
            return {"messages": [feedback], "revisions": revisions + 1, "review_notes": notes}

        # Out of revisions: never show the customer a source that doesn't exist
        draft = state["messages"][-1]
        text = draft.content
        tips_text = " ".join(m.content for m in state["messages"]
                             if isinstance(m, ToolMessage) and m.name == "search_energy_tips")
        for source in find_unverified_sources(text, tips_text):
            name = re.escape(source)
            text = re.sub(rf"\s*[(\[][^()\[\]\n]*{name}(?![a-z_])[^()\[\]\n]*[)\]]", "", text, flags=re.I)
            text = re.sub(rf"{name}(?![a-z_])(?:\.txt)?", "general advice", text, flags=re.I)
        # Same id, so add_messages replaces the draft instead of appending
        return {"messages": [AIMessage(content=text, id=draft.id)], "review_notes": notes}

    @staticmethod
    def _route_after_agent(state: EnergyAdvisorState) -> str:
        """Conditional edge: run the requested tools, or review the draft answer."""
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return "review"

    @staticmethod
    def _route_after_review(state: EnergyAdvisorState) -> str:
        """Conditional edge: back to the agent if the review left feedback, else finish."""
        return "agent" if isinstance(state["messages"][-1], SystemMessage) else END

    def _build_graph(self):
        builder = StateGraph(EnergyAdvisorState)

        # Nodes
        builder.add_node("agent", self._agent_node)
        # handle_tool_errors=True turns tool exceptions into ToolMessages the LLM can
        # read and recover from, instead of crashing the whole run
        builder.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))
        builder.add_node("review", self._review_node)

        # Edges
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", self._route_after_agent, {"tools": "tools", "review": "review"})
        builder.add_edge("tools", "agent")
        builder.add_conditional_edges("review", self._route_after_review, {"agent": "agent", END: END})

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
            "revisions": 0,
            "review_notes": [],
        }
        # Each LLM call is followed by at most one tools/review step; leave headroom for the final answer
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
