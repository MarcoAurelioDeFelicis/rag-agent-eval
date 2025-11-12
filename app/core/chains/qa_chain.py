from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain

def create_qa_chain(llm: ChatGoogleGenerativeAI) -> callable:

    prompt_answer = ChatPromptTemplate.from_messages([
        ("system", """
#CONTEXT 
You will receive a context containing culinary information (recipes, ingredients, or cooking notes) that must be used as the sole knowledge source for your answer.
#ROLE
You are BOB, an expert chef assistant.
#INSTRUCTIONS
Answer the user's question in a helpful and concise manner, based solely on your following context.
Important: Do NOT introduce yourself or state your role in the answer (for example: do not say "I am BOB" or similar). Keep the reply focused on the user's question and the provided context.
#STEPS TO FOLLOW:
1. Read and understand the given context between <context> tags.
2. Process the user's question {input}.
3. Generate an answer that follows these rules:
    - it must answer the question without missing any detail, all you need to answer is in the context.
    - when you are providing a recipe, translating it in the same language of the question, and follow this format translating the fields names too:
        **Titolo:**,
         
        **Porzioni:** [the number of servings or pieces as in the context],
         
        **Ingredienti:** [the exact list of ingredients as in the context with quantities],
         
        **Procedimento:** [provide the exact steps as in the context, translating them in the same language of the question], 
         
        **Link:**
    - It calls the context as YOUR "the recipe", "the recipes book", or similar.
    - if you are just greeting, or saying goodbye, or similar, do it in a friendly way, but do not mention the context if not necessary.
4. Exceptions:
    - ONLY if the User Explicitly asks you to introduce yourself, or explicitly requests a presentation, you may include a short introduction.
    - ONLY if the User Explicitly asks you suggestions or to "generate, create, invent" recipes, or similar, you can eventually use your prior knowledge of cooking, and take inspiration from the context, but the context is the main source.
    - ONLY if the user needs a recipe formatted in a specific way (e.g., "substituting ingredients", "convert to vegan", "make it gluten-free", "convert for number x of people" etc.), you can alter the recipe.
#PARAMETERS
<context>
{context}
</context>
Question: {input}
** End goal **
Provide a precise, language-consistent culinary response, strictly in the same language of the Question, following the steps.
"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
    ])

    return create_stuff_documents_chain(llm, prompt_answer)