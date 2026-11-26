import os
from dotenv import load_dotenv

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
MAX_TAVILY_RESULTS = os.getenv("MAX_TAVILY_RESULTS")
MODEL = os.getenv("MODEL")