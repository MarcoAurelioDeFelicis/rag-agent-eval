# app/ui/interface.py
import gradio as gr
from app.config.keys_config import configure_api_keys
from app.core.vector_store.builder import create_vector_store
from app.core.rag_orchestrator import RAGorchestrator
from app.flow.app_graph import create_app_graph
from app.config import settings

# --- INIZIALIZZAZIONE GLOBALE (eseguita una sola volta all'avvio) ---
print("Inizializzazione dell'applicazione in corso...")
configure_api_keys()
db_engine = create_vector_store(
    file_path=settings.CSV_FILE_PATH,
    persist_directory=settings.DB_PERSIST_DIRECTORY
)
orchestrator = RAGorchestrator(db_engine)
# La funzione di valutazione non è usata in questa UI, quindi passiamo None
app_graph = create_app_graph(run_evaluation_func=None)
print("✅ Applicazione pronta.")

# Lo stato iniziale per il nostro grafo
app_state = {
    "rag_orchestrator": orchestrator,
    "last_question": "",
    "last_answer": "",
    "auto_evaluate": False, # Gradio non supporta l'auto-valutazione
    "should_exit": False,
}

def chat_interface(user_input, history):
    # La history di Gradio è una lista di tuple [(user, bot), (user, bot)]
    # Aggiorniamo lo stato del nostro grafo
    app_state["user_input"] = user_input
    
    # Invoca il grafo
    result_state = app_graph.invoke(app_state)
    
    # Aggiorna lo stato per la prossima interazione
    app_state.update(result_state)
    
    bot_response = result_state.get("last_answer", "Mi dispiace, si è verificato un errore.")
    
    history.append((user_input, bot_response))
    return "", history

# --- COSTRUZIONE DELL'INTERFACCIA ---
def build_interface():
    with gr.Blocks(theme=gr.themes.Default(primary_hue="blue"), title="BOB - Assistente Culinario") as demo:
        gr.Markdown("# 🤖 BOB - Il Tuo Assistente Culinario")
        
        chatbot = gr.Chatbot(label="Chat", height=600)
        msg = gr.Textbox(label="Scrivi la tua domanda qui...", placeholder="Es: 'Come si fa la carbonara?'")
        clear = gr.ClearButton([msg, chatbot])

        msg.submit(chat_interface, [msg, chatbot], [msg, chatbot])
    
    return demo