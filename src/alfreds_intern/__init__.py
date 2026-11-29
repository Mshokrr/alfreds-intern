"""Alfred's Intern: a study assistant, built one AI-engineering concept at a time."""

from dotenv import load_dotenv

# Load .env as soon as any part of the package is imported, so every entry point
# (alfred, alfred-index, alfred-embed, the API) sees the same settings.
# Variables already set in the environment win over the file.
load_dotenv()
