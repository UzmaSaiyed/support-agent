"""Builds the support graph:

    START -> router --(intent)--> order_agent  <-> order_tools   -> END
                               -> refund_agent <-> refund_tools  -> END
                                                   refund_tools --(new pending refund)-->
                                                       refund_submitted -> approval_gate -> END
                               -> handoff                        -> END

approval_gate pauses the graph with interrupt() until a human decides (approvals CLI).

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

from app.agents import order_agent, refund_agent
from app.agents.lc_tools import ORDER_AGENT_TOOLS, REFUND_AGENT_TOOLS
from app.config import settings
from app.graph.nodes import (
    after_refund_tools,
    approval_gate,
    handoff_placeholder,
    make_agent_node,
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
) -> CompiledStateGraph:
    """Wire nodes and edges. router_llm / agent_model are injectable so tests can use fakes."""
    router_llm = router_llm or get_structured_model(RouteDecision)

    def llm_for(tools):
        return agent_model.bind_tools(tools) if agent_model else get_model_with_tools(tools)

    g = StateGraph(SupportState)

    g.add_node("router", make_router_node(router_llm))
    g.add_node("order_agent", make_agent_node(order_agent.SYSTEM_PROMPT, llm_for(ORDER_AGENT_TOOLS)))
    # ToolNode runs every tool call in the last AIMessage and adds one ToolMessage per call.
    # It also turns unknown tools / bad arguments into error messages for the model.
    g.add_node("order_tools", ToolNode(ORDER_AGENT_TOOLS))
    g.add_node("refund_agent", make_agent_node(refund_agent.SYSTEM_PROMPT, llm_for(REFUND_AGENT_TOOLS)))
    g.add_node("refund_tools", ToolNode(REFUND_AGENT_TOOLS))
    g.add_node("refund_submitted", refund_submitted)
    g.add_node("approval_gate", approval_gate)
    g.add_node("handoff", handoff_placeholder)

    g.add_edge(START, "router")
    # Conditional edge: route_by_intent returns a node name; the list documents the options
    # (and lets LangGraph draw the arrows).
    # END: the router's models all failed, it already replied "please try again".
    g.add_conditional_edges("router", route_by_intent, ["order_agent", "refund_agent", "handoff", END])

    # The Step 3 loop, as edges: agent asked for tools? -> run them -> back to the agent.
    # tools_condition returns "tools" if the last AIMessage has tool calls, else END.
    for agent, tools in (("order_agent", "order_tools"), ("refund_agent", "refund_tools")):
        g.add_conditional_edges(agent, tools_condition, {"tools": tools, END: END})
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
