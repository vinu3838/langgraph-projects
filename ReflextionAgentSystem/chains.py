from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from schema import AnswerQuestion, RevisedAnswer
from langchain_core.output_parsers import PydanticToolsParser
from langchain_core.messages import HumanMessage

import datetime
load_dotenv()

pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion])
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", 
        """ You are a AI research assistant.
         Current time : {time}.
         1. {first_instruction}
         2. Reflect and critique your answer. Be severe in your critique.
         3. After the reflection, **list 1-3 search queries separatly** for
         researching improvements. Do not include them inside the reflection.
        """,
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)

revise_instruction = (
    "Revise the previous answer based on the reflection. "
    "Remove superfluous and new information from the searches. "
    "Proved references (URLs) that contributed to the information."
    "The new information should be ~250 words."
)


first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer.",
)

llm= ChatGoogleGenerativeAI(model="gemini-2.5-pro")
first_responder_chain = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion") 


revisor_chain = actor_prompt_template.partial(
    first_instruction=revise_instruction,   
) | llm.bind_tools(
    tools=[RevisedAnswer], tool_choice="RevisedAnswer")

# response = first_responder_chain.invoke({
#     "messages": [HumanMessage(content="What are the latest advancements in AI?")],
# })

# print(response)