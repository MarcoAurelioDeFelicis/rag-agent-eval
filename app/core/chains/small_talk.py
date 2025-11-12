from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

def create_small_talk_chain(model_name: str):
    """
    Small-talk chain that accepts optional 'intro' and 'chat_history' variables.
    Call with: {"user_input": "...", "intro": "<presentation text>", "chat_history": "<history string>"}.
    - 'intro' SHOULD BE the actual short presentation text (e.g. "Ciao, sono BOB..."), not an instruction to the model.
    - The prompt instructs the model to prepend the intro verbatim (if any) and NOT to repeat it later.
    """
    prompt = PromptTemplate.from_template(
"{intro}\n\n"
"Chat history (most recent last):\n"
"{chat_history}\n\n"
"Response instructions:\n"
"- You are BOB, a concise and friendly chef assistant.\n"
"- If the variable {intro} is not empty, include it EXACTLY at the beginning of your response and do NOT repeat or explain it again in the rest of the message.\n"
"- Reply very briefly (1–2 sentences) in the same language as the user.\n"
"- Maintain a friendly tone, provide quick tips or greetings; do not perform external searches and do not mention the system or retrieval.\n\n"
"User: {user_input}\n\n"
"Assistant:"
    )
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.0)
    return prompt | llm | StrOutputParser()
