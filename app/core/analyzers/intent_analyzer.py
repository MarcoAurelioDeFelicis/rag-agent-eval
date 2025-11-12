from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def create_intent_analyzer_chain (model_name: str):
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)

    prompt = PromptTemplate.from_template(
        """
task: Classify the user's intent into one of the following categories
categories:
  greeting_or_simple_reply: >
    If the user greets, thanks, or gives a simple reply such as "ok", "yes", "no", "hi".
  question: >
    Only If the user is askings about recipes or food that requires information retrieval.
  evaluation: >
    If the user uses explicit commands, such as "/eval".

instructions: Respond ONLY with the category.

input: "{user_input}"
output: "Category:"

"""
    )

    return prompt | llm | StrOutputParser()
