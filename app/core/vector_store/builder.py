import os
from tqdm import tqdm
import logging
import pandas as pd
import ast
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Text, text as sql_text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import settings


def _ensure_sql_table(persist_directory: str, df: pd.DataFrame):
    """Crea o aggiorna le tabelle recipes + recipe_chunks in Postgres (pgvector)."""
    if not (settings.USE_POSTGRES and settings.POSTGRES_URL):
        raise RuntimeError("POSTGRES_URL non impostato: per usare Postgres imposta la variabile d'ambiente POSTGRES_URL")

    engine = create_engine(settings.POSTGRES_URL, future=True)

    with engine.begin() as conn:
        conn.execute(sql_text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(sql_text("""
        CREATE TABLE IF NOT EXISTS recipes (
            row_index INTEGER PRIMARY KEY,
            recipe_name VARCHAR(1024) NOT NULL,
            category VARCHAR(256),
            link VARCHAR(2048),
            porzioni VARCHAR(128),
            ingredients_text TEXT,
            steps TEXT,
            image_url VARCHAR(2048)
        )
        """))
        conn.execute(sql_text(f"""
        CREATE TABLE IF NOT EXISTS recipe_chunks (
            id SERIAL PRIMARY KEY,
            row_index INTEGER,
            chunk_index INTEGER,
            chunk_text TEXT,
            recipe_name VARCHAR(1024),
            category VARCHAR(256),
            embedding VECTOR({settings.PGVECTOR_DIM})
        )
        """))

    # --- Check se recipes ha già dati ---
    with engine.begin() as conn:
        count_recipes = conn.execute(sql_text("SELECT COUNT(*) FROM recipes")).scalar()

    # --- Se vuota, popoliamo da CSV ---
    if count_recipes == 0:
        meta = MetaData()
        recipes_tbl = Table("recipes", meta, autoload_with=engine)
        with engine.begin() as conn:
            for index, row in df.iterrows():
                ingredients = ""
                try:
                    ingredienti_list = ast.literal_eval(row.get('Ingredienti', '[]'))
                    ingredients = "\n".join([f"- {item[0]}: {item[1]}" for item in ingredienti_list])
                except Exception:
                    ingredients = str(row.get('Ingredienti', ''))
                stmt = pg_insert(recipes_tbl).values(
                    row_index=int(index),
                    recipe_name=str(row.get("Nome", "")),
                    category=str(row.get("Categoria", "")),
                    link=str(row.get("Link", "")),
                    porzioni=str(row.get("Persone/Pezzi", "")),
                    ingredients_text=ingredients,
                    steps=str(row.get("Steps", "")),
                    image_url=str(row.get("Image", "")) if "Image" in row else ""
                )
                stmt = stmt.on_conflict_do_update(
                    index_elements=["row_index"],
                    set_={
                        "recipe_name": stmt.excluded.recipe_name,
                        "category": stmt.excluded.category,
                        "link": stmt.excluded.link,
                        "porzioni": stmt.excluded.porzioni,
                        "ingredients_text": stmt.excluded.ingredients_text,
                        "steps": stmt.excluded.steps,
                        "image_url": stmt.excluded.image_url,
                    }
                )
                conn.execute(stmt)
        logging.info("✅ Tabella 'recipes' popolata da CSV.")
    else:
        logging.info("⏩ Tabella 'recipes' già popolata — skip CSV insert.")

    return engine


def create_vector_store(file_path: str, persist_directory: str = "db", batch_size: int = 100):
    """Costruisce il vector store usando Postgres + pgvector."""
    if not (settings.USE_POSTGRES and settings.POSTGRES_URL):
        raise RuntimeError("Postgres/pgvector è obbligatorio: imposta POSTGRES_URL nell'ambiente e riavvia")

    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)
    logging.info("Using Postgres + pgvector as vector store backend.")

    # --- Carica CSV solo se serve ---
    try:
        df = pd.read_csv(file_path).fillna('')
    except FileNotFoundError:
        logging.error(f"FATAL: CSV file not found at path: {file_path}")
        raise

    engine = _ensure_sql_table(persist_directory, df)

    # --- Controlla se recipe_chunks ha già dati ---
    with engine.begin() as conn:
        count_chunks = conn.execute(sql_text("SELECT COUNT(*) FROM recipe_chunks")).scalar()

    if count_chunks > 0:
        logging.info("⏩ Tabella 'recipe_chunks' già popolata — skip embedding generation.")
        return engine

    logging.info("🧠 Creazione dei semantic chunks e embeddings...")

    # --- Crea documenti solo se chunks mancano ---
    documents = []
    for index, row in df.iterrows():
        try:
            ingredienti_list = ast.literal_eval(row.get('Ingredienti', '[]'))
            ingredienti_str = "\n".join([f"- {item[0]}: {item[1]}" for item in ingredienti_list])
        except Exception:
            ingredienti_str = str(row.get('Ingredienti', ''))

        page_content = (
            f"Titolo: {row.get('Nome','')}\n"
            f"Categoria: {row.get('Categoria','')}\n"
            f"Porzioni: {row.get('Persone/Pezzi','')}\n\n"
            f"Ingredienti:\n{ingredienti_str}\n\n"
            f"Procedimento:\n{row.get('Steps','')}\n\n"
            f"Link: {row.get('Link','')}"
        )
        documents.append(Document(
            page_content=page_content,
            metadata={
                "row_index": index,
                "recipe_name": row.get('Nome', ''),
                "category": row.get('Categoria', '')
            }
        ))

    # --- Split semantico e embedding ---
    text_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    chunks = text_splitter.split_documents(documents)
    logging.info(f"Created {len(chunks)} semantic chunks.")

    chunk_texts = [c.page_content for c in chunks]
    chunk_embeddings = embeddings.embed_documents(chunk_texts)
    logging.info("✅ Embeddings computed.")

    # --- Inserisci chunks in batch ---
    insert_sql = """
        INSERT INTO recipe_chunks 
        (row_index, chunk_index, chunk_text, recipe_name, category, embedding)
        VALUES (:row_index, :chunk_index, :chunk_text, :recipe_name, :category, :embedding)
    """


    with engine.begin() as conn:
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            for j, c in enumerate(batch_chunks):
                idx = i + j
                vec = chunk_embeddings[idx]
                vec_str = "[" + ",".join(map(str, vec)) + "]"  # converti a stringa
                insert_stmt = sql_text("""
                    INSERT INTO recipe_chunks 
                    (row_index, chunk_index, chunk_text, recipe_name, category, embedding)
                    VALUES (:row_index, :chunk_index, :chunk_text, :recipe_name, :category, :embedding::vector)
                """)
                conn.execute(insert_stmt, {
                    "row_index": int(c.metadata.get("row_index", -1)),
                    "chunk_index": idx,
                    "chunk_text": c.page_content,
                    "recipe_name": c.metadata.get("recipe_name", ""),
                    "category": c.metadata.get("category", ""),
                    "embedding": vec_str
                })
            print(f"🧩 Inseriti chunk {i + 1}-{min(i + len(batch_chunks), len(chunks))} / {len(chunks)}")
            logging.info("✅ All chunks inserted into recipe_chunks table.")


    # --- Crea indice vettoriale ---
    try:
        with engine.begin() as conn:
            lists = int(getattr(settings, "PGVECTOR_IVF_LISTS", 100))
            conn.execute(sql_text(
                f"CREATE INDEX IF NOT EXISTS idx_recipe_chunks_embedding "
                f"ON recipe_chunks USING ivfflat (embedding) WITH (lists = {lists})"
            ))
            conn.execute(sql_text("ANALYZE recipe_chunks"))
        logging.info(f"✅ ANN ivfflat index created (lists={lists}).")
    except Exception as e:
        logging.warning(f"Could not create ivfflat index or analyze table: {e}")

    logging.info("✅ Vector chunks inserted into Postgres/pgvector.")
    return engine
