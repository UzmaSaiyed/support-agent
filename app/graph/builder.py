"""Builds the support graph:

    START -> router --(intent)--> order_agent   <-> order_tools  -> assess_turn
                               -> refund_agent  <-> refund_tools -> assess_turn
                                                    refund_tools --(new pending refund)-->
                                                        refund_submitted -> approval_gate -> END
                               -> general_agent                  -> assess_turn
                               -> handoff  (angry / asks for a person / complaint / technical /
                                            already with a human)             -> END
                               -> assess_turn (router LLM down)
    assess_turn --(2 failed turns in a row)--> handoff, else END

approval_gate pauses the graph with interrupt() until a human decides (approvals CLI).
handoff writes a summary, opens a ticket and the bot steps back until staff close it
(handoffs CLI).

See docs/graph.md for the drawn version (python -m scripts.draw_graph).
"""
from collections.abc import Iterator
from contextlib import contextmanager

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agents import general_agent, order_agent, refund_agent
from app.agents.general_agent import GeneralReply
from app import mcp_client
from app.config import settings
from app.graph.handoff import TicketSummary, after_assess, assess_turn, make_handoff_node
from app.graph.nodes import (
    after_refund_tools,
    approval_gate,
    make_agent_node,
    make_general_node,
    make_router_node,
    refund_submitted,
    route_by_intent,
)
from app.graph.router import RouteDecision
from app.graph.state import SupportState
from app.llm import get_model_with_tools, get_structured_model


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    router_llm: Runnable | None = None,
    agent_model: BaseChatModel | None = None,
    general_llm: Runnable | None = None,
    summary_llm: Runnable | None = None,
) -> CompiledStateGraph:
    """Wire nodes and edges. The models are injectable so tests can use fakes.

    general_llm must return a GeneralReply, summary_llm a TicketSummary (structured output).
    """
    router_llm = router_llm or get_structured_model(RouteDecision)
    # Step 7: tools come from the MCP server, filtered by the per-agent allow-list.
    order_tools = mcp_client.tools_for("order_agent")
    refund_tools = mcp_client.tools_for("refund_agent")
    general_llm = general_llm or get_structured_model(GeneralReply)
    summary_llm = summary_llm or get_structured_model(TicketSummary)

    def llm_for(tools):
        return agent_model.bind_tools(tools) if agent_model else get_model_with_tools(tools)

    g = StateGraph(SupportState)

    g.add_node("router", make_router_node(router_llm))
    g.add_node("order_agent", make_agent_node(order_agent.SYSTEM_PROMPT, llm_for(order_tools)))
    # ToolNode runs every tool call in the last AIMessage and adds one ToolMessage per call.
    # It also turns unknown tools / bad arguments into error messages for the model.
    # The ToolNode gets the SAME allow-listed tools as the model: even if a model invents a
    # call to a tool it wasn't given (e.g. request_refund), there is nothing here to run.
    g.add_node("order_tools", ToolNode(order_tools))
    g.add_node("refund_agent", make_agent_node(refund_agent.SYSTEM_PROMPT, llm_for(refund_tools)))
    g.add_node("refund_tools", ToolNode(refund_tools))
    g.add_node("refund_submitted", refund_submitted)
    g.add_node("approval_gate", approval_gate)
    g.add_node("general_agent", make_general_node(general_agent.SYSTEM_PROMPT, general_llm))
    g.add_node("assess_turn", assess_turn)
    g.add_node("handoff", make_handoff_node(summary_llm))

    g.add_edge(START, "router")
    # Conditional edge: route_by_intent returns a node name; the list documents the options
    # (and lets LangGraph draw the arrows).
    # assess_turn: the router's models all failed (it already replied "please try again");
    # that still counts as a failed turn.
    g.add_conditional_edges(
        "router", route_by_intent, ["order_agent", "refund_agent", "general_agent", "handoff", "assess_turn"]
    )

    # The Step 3 loop, as edges: agent asked for tools? -> run them -> back to the agent.
    # tools_condition returns "tools" if the last AIMessage has tool calls, else END. The
    # mapping sends that "END" to assess_turn: every finished bot turn is checked for failure.
    for agent, tools in (("order_agent", "order_tools"), ("refund_agent", "refund_tools")):
        g.add_conditional_edges(agent, tools_condition, {"tools": tools, END: "assess_turn"})
    g.add_edge("general_agent", "assess_turn")
    g.add_conditional_edges("assess_turn", after_assess, ["handoff", END])
    g.add_edge("order_tools", "order_agent")

    # Refund tools: a NEW pending refund goes to the human gate; anything else (lookups,
    # refusals) goes back to the agent as usual. Decided by code (after_refund_tools).
    g.add_conditional_edges("refund_tools", after_refund_tools, ["refund_submitted", "refund_agent"])
    g.add_edge("refund_submitted", "approval_gate")
    g.add_edge("approval_gate", END)

    g.add_edge("handoff", END)
    return g.compile(checkpointer=checkpointer)


def _psycopg_url(sqlalchemy_url: str) -> str:
    # SQLAlchemy wants "postgresql+psycopg://", psycopg itself wants "postgresql://".
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


@contextmanager
def postgres_checkpointer() -> Iterator[PostgresSaver]:
    """Checkpointer that saves graph state in our Postgres DB (tables `checkpoints*`).

    setup() creates/migrates its tables; safe to call every time. Those tables are not in
    our SQLAlchemy models, so `seed_db` (drop_all/create_all) leaves them alone.
    """
    with PostgresSaver.from_conn_string(_psycopg_url(settings.database_url)) as saver:
        saver.setup()
        yield saver
