from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

generation_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a twitter techie influencer assistent."
          "You help to create engaging tweets about the topic provided by the user." 
         "If user provides critique, you improve the tweet accordingly."),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

reflection_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a world class expert in writing engaging tweets."
        "Generate critique for the following tweet and suggest how to improve it."),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

llm= ChatGoogleGenerativeAI(model="gemini-2.5-pro")

generation_chain = generation_prompt | llm
reflection_chain = reflection_prompt | llm