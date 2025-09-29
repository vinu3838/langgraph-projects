from typing import List
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import END, MessageGraph
from chains import first_responder_chain, revisor_chain
from execute_tools import execute_tools

MAX_TOOL_VISITS = 2

graph = MessageGraph()
graph.add_node("draft", first_responder_chain)
graph.add_node("revisor", revisor_chain)
graph.add_node("execute_tools", execute_tools)


graph.add_edge("draft", "execute_tools")
graph.add_edge("execute_tools", "revisor")

def event_loop(state: List[BaseMessage]) -> str:
    count_tool_visits = sum(isinstance(m, ToolMessage) for m in state)
    if count_tool_visits >= MAX_TOOL_VISITS:
        return END
    return "execute_tools"

graph.add_conditional_edges("revisor", event_loop, {
    "execute_tools": "execute_tools", END: END})

graph.set_entry_point("draft")
app = graph.compile()

print(app.get_graph().draw_mermaid())  # Optional: visualize the graph
app.get_graph().print_ascii()

response = app.invoke("What are the latest advancements in AI?")

print(response)