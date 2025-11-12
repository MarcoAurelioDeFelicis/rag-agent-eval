# app/core/rag_orchestrator.py

import logging
import time
from typing import List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy import create_engine, text as sql_text
from google.api_core.exceptions import ResourceExhausted

from app.config import settings
from langchain_huggingface import HuggingFaceEmbeddings

class RAGorchestrator:
    def __init__(self, db_engine): # Ora accettiamo l'engine del DB direttamente
        
        # --- MODELLI LLM ---
        self.primary_llm = ChatGoogleGenerativeAI(model=settings.RAG_LLM_MODEL, temperature=0.7)
        self.fallback_llm = ChatGoogleGenerativeAI(model=settings.FALLBACK_LLM_MODEL, temperature=0.7)
        
        # --- COMPONENTI STATICI ---
        if not db_engine:
            raise ValueError("L'engine del database non può essere None.")
        self.engine = db_engine
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)

        # --- GESTIONE CHAT HISTORY E TIMEOUT ---
        self.chat_history = []
        self.last_retrieved_docs = []
        self.last_interaction_time = None
        self.inactivity_timeout = 86400  # 1 giorno in secondi

        # --- CREAZIONE DELLA CATENA RAG PRINCIPALE (LCEL) ---
        prompt_template = PromptTemplate.from_template(
            """Sei BOB, un assistente chef esperto. Usa SOLO il CONTESTO fornito (ricette, ingredienti, passaggi, link) per rispondere alla domanda dell'utente.
Se il contesto è vuoto o non pertinente, rispondi che non hai informazioni sufficienti per rispondere.
Rispondi in modo conciso e nella stessa lingua dell'utente. NON presentarti, a meno che non sia la prima interazione.

CONTESTO:
{context}

DOMANDA UTENTE: {input}

RISPOSTA:"""
        )

        # Definiamo la catena che formatta i documenti in una stringa di contesto
        def format_docs(docs: List[Document]) -> str:
            if not docs:
                return "Nessun contesto trovato."
            return "\n\n---\n\n".join([d.page_content for d in docs])

        # Costruiamo la catena RAG completa
        self.rag_chain = (
            # Il dizionario definisce gli input per il prompt
            {"context": self._retrieve_docs, "input": RunnablePassthrough()}
            | prompt_template
            | self.primary_llm
            | StrOutputParser()
        )
        
        # Catena di fallback in caso di errore
        self.fallback_rag_chain = (
            {"context": self._retrieve_docs, "input": RunnablePassthrough()}
            | prompt_template
            | self.fallback_llm
            | StrOutputParser()
        )

    def _retrieve_docs(self, user_input: str) -> List[Document]:
        """Esegue la ricerca di similarità su pgvector e restituisce i documenti."""
        logging.info(f"Recupero documenti per la query: '{user_input}'")
        q_vec = self.embeddings.embed_query(user_input)
        vec_literal = "[" + ",".join(map(str, q_vec)) + "]" # Formattazione corretta per SQL
        
        # Query che fa un JOIN per ottenere anche link e immagine direttamente
        sql = sql_text(
            """
            SELECT 
                rc.chunk_text, 
                rc.recipe_name, 
                rc.category, 
                rc.row_index, 
                r.link, 
                r.image_url,
                r.porzioni
            FROM recipe_chunks rc 
            LEFT JOIN recipes r ON rc.row_index = r.row_index 
            ORDER BY rc.embedding <-> :vec
            LIMIT :k
            """
        )
        
        with self.engine.connect() as conn:
            # Usiamo i settings per il top_k
            results = conn.execute(sql, {"vec": vec_literal, "k": settings.DEFAULT_RETRIEVER_TOP_K}).fetchall()
        
        docs = []
        if not results:
            logging.warning("La ricerca vettoriale non ha prodotto risultati.")
            return docs

        for row in results:
            # Uniamo tutte le informazioni in un unico testo di contesto
            content = (
                f"{row.chunk_text}\n\n"
                f"--- Dettagli Ricetta ---\n"
                f"Nome: {row.recipe_name}\n"
                f"Categoria: {row.category}\n"
                f"Porzioni: {row.porzioni}\n"
                f"Link alla ricetta completa: {row.link}\n"
                f"Immagine: {row.image_url}"
            )
            docs.append(Document(
                page_content=content, 
                metadata={
                    "recipe_name": row.recipe_name, 
                    "category": row.category, 
                    "row_index": row.row_index
                }
            ))
        
        self.last_retrieved_docs = docs # Salviamo per eventuale debug
        logging.info(f"Recuperati {len(docs)} documenti.")
        return docs

    def invoke(self, user_input: str) -> str:
        """Invoca la catena RAG gestendo la cronologia e il fallback."""
        
        # --- GESTIONE TIMEOUT CRONOLOGIA ---
        if self.last_interaction_time and (time.time() - self.last_interaction_time) > self.inactivity_timeout:
            logging.info(f"Timeout di inattività. La cronologia della chat è stata resettata.")
            self.chat_history = []
        self.last_interaction_time = time.time()
        
        # --- GESTIONE PRIMO MESSAGGIO ---
        if not self.chat_history:
            qa_input_text = (
                f"Questa è la prima interazione con l'utente. "
                f"Dagli il benvenuto, presentati come BOB (il suo assistente culinario) e poi rispondi alla sua domanda. "
                f"La sua domanda è: '{user_input}'"
            )
        else:
            # Per ora, non usiamo la history nella catena RAG, ma la manteniamo per usi futuri
            qa_input_text = user_input

        try:
            # --- ESECUZIONE CATENA PRINCIPALE ---
            response = self.rag_chain.invoke(qa_input_text)
        
        except ResourceExhausted as e:
            logging.warning(f"LLM primario ha esaurito le risorse: {e}. Eseguo il fallback su '{settings.FALLBACK_LLM_MODEL}'.")
            # --- ESECUZIONE CATENA DI FALLBACK ---
            response = self.fallback_rag_chain.invoke(qa_input_text)
        
        except Exception as e:
            logging.error(f"Si è verificato un errore imprevisto nella catena RAG: {e}")
            response = "Mi dispiace, si è verificato un errore interno. Riprova."

        # --- AGGIORNAMENTO CRONOLOGIA CHAT ---
        self.chat_history.append(HumanMessage(content=user_input))
        self.chat_history.append(AIMessage(content=response))
        if len(self.chat_history) > 20: 
            self.chat_history = self.chat_history[-20:]
            
        return response