from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.tools.tools import WebAgentState, scrape_url_tool, web_search_tool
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

search_agent = create_agent(
    model=model,
    tools=[web_search_tool],
    state_schema=WebAgentState,
    system_prompt=SEARCH_SYSTEM_PROMPT,
)

reader_agent = create_agent(
    model=model,
    tools=[scrape_url_tool],
    state_schema=WebAgentState,
    system_prompt=SCRAPE_SYSTEM_PROMPT,
)

writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. Write clear, structured and insightful reports.",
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
        - Sources (list only the URLs explicitly present in the research gathered)

        Be detailed, factual, and professional.
        """,
    ),
])

writer_chain = writer_prompt | model | StrOutputParser()

critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a sharp and constructive research critic. Be honest and specific.",
    ),
    (
        "human",
        """
        Review the research report below and evaluate it strictly:

        Report: {report}

        Respond in this exact format:

        Score: X/10

        Strengths:
        - ...
        - ...

        Areas to improve:
        - ...
        - ...

        One line verdict: ...
        """,
    ),
])

critic_chain = critic_prompt | model | StrOutputParser()