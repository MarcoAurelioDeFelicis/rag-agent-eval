import time
import logging
from typing import Any
from langchain_core.runnables import RunnableParallel
from app.core.chains.small_talk import create_small_talk_chain
from app.config import settings

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.flow.app_state import AppState
from app.core.analyzers.intent_analyzer import create_intent_analyzer_chain
from app.core.analyzers.query_analyzer import create_query_analyzer_chain

class AppNodes:

    def __init__(self, run_evaluation_func: Any):
        self.run_evaluation = run_evaluation_func
        self.intent_analyzer = create_intent_analyzer_chain(settings.ANALYZER_LLM_MODEL)
        self.query_analyzer = create_query_analyzer_chain(settings.ANALYZER_LLM_MODEL)
        
        # Runnable per l'analisi parallela
        self.parallel_analyzer = RunnableParallel(
            intent=self.intent_analyzer,
            query_analysis=self.query_analyzer
        )

        # --- small talk fast path (creata dal modulo dedicato) ---
        try:
            self.small_talk_chain = create_small_talk_chain(settings.SMALL_TALK_MODEL)
        except Exception as e:
            logging.warning(f"Failed to create small_talk_chain: {e}", exc_info=False)
            self.small_talk_chain = None
        # Simple in-memory cache for small-talk: {normalized_user_input: response}
        self.small_talk_cache: dict[str, str] = {}

    def pre_analysis(self, state: AppState) -> AppState:

        print("🤖 Analyzing intent and query...")
        user_input = state["user_input"]
        
        # Determina il primo messaggio basandosi sul flag persistente nello stato.
        # Usare has_interacted evita dipendenze da come l'orchestrator mantiene chat_history
        is_first_message = not state.get("has_interacted", False)
        
        analysis_result = self.parallel_analyzer.invoke({"user_input": user_input})
        
        print (f"°°°Detected intent: {analysis_result['intent']}")
        return {
            "is_first_message": is_first_message,
            "intent": analysis_result["intent"],
            "query_analysis": analysis_result["query_analysis"]
        }

    def process_question(self, state: AppState) -> AppState:

        print("\n🤖 Assistant: Thinking...")
        orchestrator = state["rag_orchestrator"]
        user_input = state["user_input"]
        answer = orchestrator.invoke(user_input)

        print("\n" + "="*50)
        print("🔍 CONTEXT RETRIEVED AND PASSED TO LLM:")
        retrieved_context = orchestrator.last_retrieved_docs
        if retrieved_context:
            for i, doc in enumerate(retrieved_context):
                print(f"--- Document {i+1} ---\n{doc.page_content}\n")
        else:
            print("!!! NO CONTEXT RETRIEVED !!!")
        print("="*50 + "\n")

        print("\n🤖 Assistant:", answer)

        # Auto-evaluation se abilitata
        if state["auto_evaluate"]:
            try:
                self.run_evaluation(user_input, answer, retrieved_context)
            except Exception as e:
                logging.error(f"Auto-evaluation failed with an error: {e}", exc_info=True)
                print("\n🤖 Assistant: Automatic evaluation failed. Check logs for details.")
        
        # Imposta has_interacted=True per indicare che la conversazione è iniziata
        return {
            "last_question": user_input,
            "last_answer": answer,
            "has_interacted": True
        }
    
    def handle_small_talk(self, state: AppState) -> AppState:
        user_input = state.get("user_input", "")
        is_first = state.get("is_first_message", False)
        # Pass a short greeting text as intro (this will be prepended verbatim by the small-talk chain).
        # Do NOT pass an "instruction" like "introduce yourself"; the chain itself will include the intro text at the start.
        intro = "Ciao, sono BOB, il tuo assistente chef. Posso aiutarti con ricette e suggerimenti rapidi." if is_first else ""

        # Recupera la chat history dall'orchestrator (se presente) e formatta in testo leggibile.
        orchestrator = state.get("rag_orchestrator")
        chat_history_str = ""
        if orchestrator is not None:
            chat_hist = getattr(orchestrator, "chat_history", None)
            if chat_hist:
                try:
                    parts = []
                    for m in chat_hist:
                        # supporta dict-like, oggetti con attributi, o semplici stringhe
                        if isinstance(m, dict):
                            role = m.get("role", "user")
                            content = m.get("content", "") or m.get("message", "")
                        else:
                            role = getattr(m, "role", None) or getattr(m, "type", None) or "msg"
                            content = getattr(m, "content", None) or getattr(m, "message", None) or str(m)
                        parts.append(f"{role}: {content}")
                    chat_history_str = "\n".join(parts)
                except Exception:
                    # fallback semplice
                    chat_history_str = str(chat_hist)
        # Check cache first (simple normalization)
        cache_key = user_input.strip().lower()
        if cache_key and cache_key in self.small_talk_cache:
            cached = self.small_talk_cache[cache_key]
            print(f"\n🤖 Assistant (cached): {cached}")
            # segnala che è avvenuta un'interazione per non ripetere l'introduzione
            return {"last_answer": cached, "has_interacted": True}
        try:
            if not getattr(self, "small_talk_chain", None):
                raise RuntimeError("small_talk_chain not initialized")
            response = self.small_talk_chain.invoke({
                "user_input": user_input,
                "intro": intro,
                "chat_history": chat_history_str
            })
            print(f"\n🤖 Assistant: {response}")
            # cache the small-talk reply (avoid re-generating identical replies)
            if cache_key:
                self.small_talk_cache[cache_key] = response
            # segnala che è avvenuta un'interazione per non ripetere l'introduzione
            return {"last_answer": response, "has_interacted": True}
        except Exception as e:
            logging.warning(f"Small-talk model failed or unavailable, falling back to generic reply: {e}", exc_info=False)
            fallback = "Certo!" if not is_first else "Ciao, sono BOB, il tuo assistente chef. Certo!"
            print(f"\n🤖 Assistant: {fallback}")
            # cache fallback for this input too
            if cache_key:
                self.small_talk_cache[cache_key] = fallback
            return {"last_answer": fallback, "has_interacted": True}

    def handle_evaluation(self, state: AppState) -> AppState:

        last_question = state.get("last_question")
        last_answer = state.get("last_answer")
        orchestrator = state["rag_orchestrator"]

        if last_question and last_answer:
            try:
                self.run_evaluation(last_question, last_answer, orchestrator.last_retrieved_docs)
            except Exception as e:
                logging.error(f"Evaluation failed with an error: {e}", exc_info=True)
                print("\n🤖 Assistant: Evaluation failed. Check logs for details.")
        else:
            print("\n🤖 Assistant: You must ask a question before you can evaluate an answer.")
        
        return {} # Non modifica lo stato principale

    def handle_exit(self, state: AppState) -> AppState:

        print("👋 See you next time!")
        return {"should_exit": True}

    def router(self, state: AppState) -> str:
        intent = state["intent"]

        if intent == "exit":
            return "handle_exit"
        elif intent == "evaluation":
            return "handle_evaluation"
        elif intent == "greeting_or_simple_reply":
            return "handle_small_talk"
        else: # "question"
            return "process_question"