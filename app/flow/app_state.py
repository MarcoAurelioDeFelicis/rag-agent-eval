from typing import TypedDict, Any

class AppState(TypedDict):

    rag_orchestrator: Any  # Per evitare import circolari, usiamo Any
    user_input: str
    last_question: str
    last_answer: str
    auto_evaluate: bool
    should_exit: bool
    intent: str
    is_first_message: bool  # Indica se il messaggio corrente è il primo della chat (impostato in pre_analysis)
    has_interacted: bool  # Indica se è già avvenuta almeno una interazione (usato per evitare ripetere l'introduzione)