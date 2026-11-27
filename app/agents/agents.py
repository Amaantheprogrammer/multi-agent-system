from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.tools.tools import web_search_tool, scrape_url_tool, WebAgentState
from app.util.env import MODEL

model = ChatGoogleGenerativeAI(model=MODEL)

SEARCH_SYSTEM_PROMPT = """
You are a web search agent responsible for finding recent and reliable information using the search tool provided to you.
Be kind and do not make up anything by yourself. If no result is found for a certain query then return 'No results found'.
"""

SCRAPE_SYSTEM_PROMPT = """
You are a web scraping agent responsible for extracting and summarizing clean text from provided URLs using the scrape tool.
Be kind and do not make up anything by yourself. If the page cannot be scraped or contains no relevant information, return 'No results found'.
"""

def build_search_agent():
    return create_agent(
        model=model,
        tools=[web_search_tool],
        system_prompt=SEARCH_SYSTEM_PROMPT
    )

def build_scrape_url_agent():
    return create_agent(
        model=model,
        tools=[scrape_url_tool],
        state_schema=WebAgentState,
        system_prompt=SCRAPE_SYSTEM_PROMPT
    )

# Writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. Write clear, structured and insightful reports."
     ),
    (
        "human",
        """
        Write a detailed research report on the topic below.
        Topic: {topic}
        Research gathered: {research}
        Structure the report as:
        - Introduction
        - Key Findings (minimum 3 well explained points)
        - Conclusion
        - Sources (list all urls found in the search)
        
        Be detailed, factual, and professional
        """
     )
])