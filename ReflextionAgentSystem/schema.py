from pydantic import BaseModel, Field
from typing import List

class Reflection(BaseModel):
    missing: str = Field(description="Critique what is missing in the response.")
    superfluous: str = Field(description="Critique what is superfluous in the response.")

class AnswerQuestion(BaseModel):
    answer: str = Field(description="~250 word answer to the question.")
    search_queries: List[str] = Field(description="1-3 search queries for further research to address the critique of your current answer.")
    reflection: Reflection = Field(description="Your reflections on the answer provided.")

class RevisedAnswer(AnswerQuestion):
    refrences: List[str] = Field(description="List of URLs used in the answer.")