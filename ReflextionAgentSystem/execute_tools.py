import json
from typing import List, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langchain_community.tools import TavilySearchResults

tavily_search_tool = TavilySearchResults()
def execute_tools(state: List[BaseMessage]) -> List[BaseMessage]:
    last_ai_message: AIMessage = state[-1]

    if not hasattr(last_ai_message, 'tool_calls') or not last_ai_message.tool_calls:
        return []
    
    tool_messages = []
    for tool_call in last_ai_message.tool_calls:
        if tool_call["name"] in ["AnswerQuestion", "RevisedAnswer"]:
            call_id = tool_call["id"]
            search_queries = tool_call["args"].get("search_queries", [])
            query_results = {}
            for query in search_queries:
                search_result = tavily_search_tool.run(query)
                query_results[query] = search_result

            tool_messages.append(ToolMessage(
                content=json.dumps(query_results),
                tool_call_id=call_id
            ))
    return tool_messages