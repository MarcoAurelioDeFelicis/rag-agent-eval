# main.py
from app.ui.interface import build_interface
import os
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    # Imposta una variabile d'ambiente per Hugging Face (best practice)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    demo = build_interface()
    demo.launch()