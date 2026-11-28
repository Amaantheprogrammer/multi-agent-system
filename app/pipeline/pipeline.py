import asyncio
import httpx

from app.agents.agents import critic_chain, reader_agent, search_agent, writer_chain

async def run_research_pipeline(topic: str, client: httpx.AsyncClient) -> dict[str, str]:
    # 1. Search agent
    search_result = await search_agent.ainvoke(
        {
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")],
            "client": client,
        }
    )
    raw_search = search_result["messages"][-1].content
    search_results = raw_search[0]["text"] if isinstance(raw_search, list) else str(raw_search)

    # 2. Reader agent
    reader_result = await reader_agent.ainvoke(
        {
            "messages": [
                (
                    "user",
                    f"Based on the following search results about '{topic}', "
                    f"pick the most relevant URL and scrape it for deeper content.\n\n"
                    f"Search Results:\n{search_results}",
                )
            ],
            "client": client,
        }
    )
    raw_scrape = reader_result["messages"][-1].content
    scraped_result = raw_scrape[0]["text"] if isinstance(raw_scrape, list) else str(raw_scrape)

    # 3. Writer chain
    research_combined = (
        f"SEARCH RESULTS:\n{search_results}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{scraped_result}\n\n"
    )
    report = await writer_chain.ainvoke({"topic": topic, "research": research_combined})

    # 4. Critic chain
    critic = await critic_chain.ainvoke({"report": report})

    return {
        "topic": topic,
        "search_results": search_results,
        "scraped_result": scraped_result,
        "report": report,
        "critic": critic,
    }


if __name__ == "__main__":
    async def _main() -> None:
        topic = input("Enter a topic: ")
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(10.0, connect=4.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"},
        ) as client:
            result = await run_research_pipeline(topic, client)
            print("\n=== REPORT ===\n", result["report"])
            print("\n=== CRITIC ===\n", result["critic"])

    asyncio.run(_main())