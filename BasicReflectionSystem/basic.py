from typing import List, Sequence
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langgraph.graph import END, MessageGraph
from chains import generation_chain, reflection_chain

load_dotenv()

graph = MessageGraph()
REFLECT="reflect"
GENERATE="generate"

def generate_node(messages: List[BaseMessage]) -> List[BaseMessage]:
    response = generation_chain.invoke({"messages": messages})
    return response

def reflect_node(messages: List[BaseMessage]) -> List[BaseMessage]:
    response = reflection_chain.invoke({"messages": messages})
    return [HumanMessage(content=response.content)]

graph.add_node(GENERATE, generate_node)
graph.add_node(REFLECT, reflect_node)

graph.set_entry_point(GENERATE)

def should_continue(messages: Sequence[BaseMessage]):
    if len(messages) > 4:
        return END
    return REFLECT

graph.add_conditional_edges(GENERATE, should_continue, {END: END, REFLECT: REFLECT})
graph.add_edge(REFLECT, GENERATE)

app = graph.compile()

print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

response = app.invoke(HumanMessage(content="Create a tweet about the latest in AI."))
print("Final response:")
print(response)