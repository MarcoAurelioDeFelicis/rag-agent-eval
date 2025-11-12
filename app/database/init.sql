-- Ensure pgvector extension is available
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS recipes (
  row_index INTEGER PRIMARY KEY,
  recipe_name VARCHAR(1024) NOT NULL,
  category VARCHAR(256),
  link VARCHAR(2048),
  porzioni VARCHAR(128),
  ingredients_text TEXT,
  steps TEXT,
  image_url VARCHAR(2048)
);

CREATE TABLE IF NOT EXISTS recipe_chunks (
  id SERIAL PRIMARY KEY,
  row_index INTEGER,
  chunk_index INTEGER,
  chunk_text TEXT,
  recipe_name VARCHAR(1024),
  category VARCHAR(256),
  embedding VECTOR(768)
);

-- Index on category or recipe_name for faster lookups if needed
CREATE INDEX IF NOT EXISTS idx_recipes_category ON recipes (category);
CREATE INDEX IF NOT EXISTS idx_recipes_name ON recipes (recipe_name);
-- Optional ANN index (requires ivfflat to be configured on the server)
-- CREATE INDEX idx_recipe_chunks_embedding ON recipe_chunks USING ivfflat (embedding);
