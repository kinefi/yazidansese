"""
Stores constant values used across the application.
"""

ACRONYMS_URL = "https://gist.githubusercontent.com/tekrei/d9b4b97a3d932014521d4692aa012813/raw/acronyms.json"
MAX_FILE_SIZE_MB = 20  # Maximum uploaded document size in MB.
SUPPORTED_DOCUMENT_EXTENSIONS = (".pdf", ".docx", ".epub", ".txt", ".md")
MAX_SECTION_CHARS = 20_000  # Longer sections are split into several MP3 files.
MAX_EPUB_UNPACKED_MB = 200  # Guards against zip bombs.
