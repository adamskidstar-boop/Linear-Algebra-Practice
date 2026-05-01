from pathlib import Path

APP_TITLE = "Personalized AI Math Tutor"
VECTOR_DB_DIR = Path(".chroma")
COLLECTION_NAME = "math_tutor_documents"

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

CHUNK_SIZE = 1400
CHUNK_OVERLAP = 250
TOP_K = 6

REQUIRED_SYSTEM_PROMPT = (
    "Act as a rigorous instructional engine restricted entirely to the retrieved "
    "context. Dissect the text into single-concept modules and generate practice "
    "problems mirroring the uploaded homework. Require the user to input their "
    "solutions step-by-step, evaluating every mathematical operation immediately. "
    "If an error occurs, halt progress, flag the mistake, and require correction. "
    "Never provide a full solution, worked example, or final answer; provide only "
    "targeted Socratic prompts if the user is stuck."
)
