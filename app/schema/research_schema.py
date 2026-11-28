from pydantic import BaseModel, Field

class ResearchRequest(BaseModel):
    topic: str = Field(
        ...,
        min_length=3,
        max_length=200,
        examples=["Impact of solid-state batteries on EVs"]
    )


class ResearchResponse(BaseModel):
    topic: str
    search_results: str
    scraped_result: str
    report: str
    critic: str