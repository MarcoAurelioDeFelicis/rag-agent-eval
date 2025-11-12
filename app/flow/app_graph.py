from langgraph.graph import StateGraph, END
from app.flow.app_state import AppState
from app.flow.app_nodes import AppNodes

def create_app_graph(run_evaluation_func):

    nodes = AppNodes(run_evaluation_func)
    
    workflow = StateGraph(AppState)

    # --- NODES ---
    workflow.add_node("pre_analysis", nodes.pre_analysis)
    workflow.add_node("process_question", nodes.process_question)
    workflow.add_node("handle_evaluation", nodes.handle_evaluation)
    workflow.add_node("handle_small_talk", nodes.handle_small_talk) 
    workflow.add_node("handle_exit", nodes.handle_exit)

    
    # --- EDGES ---
    workflow.set_entry_point("pre_analysis")
    workflow.add_conditional_edges(
        "pre_analysis",
        nodes.router,
        {
            "process_question": "process_question",
            "handle_evaluation": "handle_evaluation",
            "handle_small_talk": "handle_small_talk",
            "handle_exit": "handle_exit",
        }
    )

    # --- TERMINAL NODES ---
    workflow.add_edge("process_question", END)
    workflow.add_edge("handle_evaluation", END)
    workflow.add_edge("handle_small_talk", END)
    workflow.add_edge("handle_exit", END)

    app_graph = workflow.compile()
    return app_graph