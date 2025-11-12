# ingest_chunks.py
import os
import pandas as pd
import logging
from tqdm import tqdm
import json

from sqlalchemy import create_engine, text as sql_text
from dotenv import load_dotenv

# --- IMPOSTAZIONI ---
INPUT_CSV_FILE = "app/data/chunks_with_embeddings.csv"
PGVECTOR_DIM = 768  # Deve corrispondere al modello usato in Colab

# Configurazione del logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def ingest_from_csv():
    """
    Legge un CSV con chunk e embedding e li inserisce in un database
    Postgres/pgvector.
    """
    # --- 1. CARICAMENTO CREDENZIALI E CONNESSIONE AL DB ---
    logging.info("Caricamento delle credenziali dal file .env...")
    load_dotenv()
    
    db_user = os.getenv("POSTGRES_USER")
    db_password = os.getenv("POSTGRES_PASSWORD")
    db_name = os.getenv("POSTGRES_DB")
    db_port = os.getenv("POSTGRES_PORT")
    db_host = "localhost" # Poiché lo script è in esecuzione sulla macchina host

    if not all([db_user, db_password, db_name, db_port]):
        logging.error("Errore: una o più variabili d'ambiente del database non sono impostate nel file .env.")
        return

    postgres_url = f"postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
    
    try:
        engine = create_engine(postgres_url, future=True)
        logging.info("✅ Connessione al database stabilita.")
    except Exception as e:
        logging.error(f"❌ Impossibile connettersi al database. Controlla le credenziali e che Docker sia in esecuzione. Errore: {e}")
        return

    # --- 2. PREPARAZIONE DEL DATABASE ---
    logging.info("Verifica e preparazione della tabella 'recipe_chunks'...")
    with engine.begin() as conn:
        conn.execute(sql_text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(sql_text("""
        CREATE TABLE IF NOT EXISTS recipe_chunks (
            id SERIAL PRIMARY KEY,
            row_index INTEGER,
            chunk_index INTEGER,
            chunk_text TEXT,
            recipe_name VARCHAR(1024),
            category VARCHAR(256),
            embedding VECTOR(:dim)
        )
        """), {"dim": PGVECTOR_DIM})
        logging.warning("Svuotamento della tabella 'recipe_chunks' per evitare duplicati...")
        conn.execute(sql_text("TRUNCATE TABLE recipe_chunks RESTART IDENTITY"))
    logging.info("✅ Tabella pronta per l'inserimento.")

    # --- 3. LETTURA CSV E INSERIMENTO DATI ---
    try:
        df = pd.read_csv(INPUT_CSV_FILE)
        logging.info(f"Letti {len(df)} chunk dal file '{INPUT_CSV_FILE}'.")
    except FileNotFoundError:
        logging.error(f"FATAL: File '{INPUT_CSV_FILE}' non trovato. Assicurati di averlo scaricato da Colab e messo nella cartella del progetto.")
        return

    logging.info("Inizio dell'inserimento dei dati nel database...")
    with engine.begin() as conn:
        for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Inserimento chunk"):
            # json.loads riconverte la stringa in una lista di float
            embedding_list = json.loads(row["embedding"])
            # Convertiamo la lista in una stringa nel formato richiesto da pgvector "[1.2,3.4,...]"
            embedding_str = str(embedding_list)

            conn.execute(sql_text("""
                INSERT INTO recipe_chunks 
                (row_index, chunk_index, chunk_text, recipe_name, category, embedding)
                VALUES (:row_index, :chunk_index, :chunk_text, :recipe_name, :category, :embedding)
            """), {
                "row_index": int(row["row_index"]),
                "chunk_index": int(row["chunk_index"]),
                "chunk_text": row["chunk_text"],
                "recipe_name": row["recipe_name"],
                "category": row["category"],
                "embedding": embedding_str
            })

    logging.info("✅ Dati inseriti con successo.")
    
    # --- 4. CREAZIONE DELL'INDICE VETTORIALE ---
    logging.info("Creazione dell'indice IVFFlat per ottimizzare le ricerche...")
    with engine.begin() as conn:
        num_chunks = len(df)
        lists = max(1, min(100, int(num_chunks / 10)))
        
        conn.execute(sql_text("DROP INDEX IF EXISTS idx_recipe_chunks_embedding"))
        conn.execute(sql_text(f"""
            CREATE INDEX idx_recipe_chunks_embedding 
            ON recipe_chunks 
            USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists})
        """))
        conn.execute(sql_text("ANALYZE recipe_chunks"))
    
    logging.info(f"🎉🎉🎉 PROCESSO COMPLETATO! Il database locale è stato popolato con {len(df)} chunk. 🎉🎉🎉")
    logging.info("Ora la tua applicazione principale dovrebbe avviarsi istantaneamente.")

if __name__ == "__main__":
    ingest_from_csv()