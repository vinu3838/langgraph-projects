from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import ToolNode
# from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from dotenv import load_dotenv

load_dotenv()

sqllite_conn = sqlite3.connect('chatbot_memory.sqlite', check_same_thread=False)

memory = SqliteSaver(sqllite_conn)
# memory = MemorySaver()

llm= ChatGroq(model="llama-3.1-8b-instant")

class BasicChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]    

search_tool = TavilySearchResults(search_depth="basic")
tools = [search_tool]

llm_with_tools = llm.bind_tools(tools=tools)

def chatbot(state: BasicChatState) -> AIMessage:
    return {
        "messages": [llm_with_tools.invoke(state["messages"])]
    }

def tools_router(state: BasicChatState):
    last_message = state["messages"][-1]
    if hasattr(last_message, 'tool_calls') and len(last_message.tool_calls) > 0:
        return "tool_node"
    return END

tool_node = ToolNode(tools=tools)

graph = StateGraph(BasicChatState)

graph.add_node("chatbot", chatbot)
graph.add_node("tool_node", tool_node)
graph.add_conditional_edges("chatbot", tools_router, {
    "tool_node": "tool_node", END: END})
graph.add_edge("tool_node", "chatbot")
graph.set_entry_point("chatbot")

app = graph.compile(checkpointer=memory)
config = {
    "configurable": {
        "thread_id": 1
    },
}

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit", "end"]:
        break
    response = app.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
    print("AI:", response["messages"])