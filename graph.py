from typing import TypedDict
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-3n-E4B-it",
    temperature=0.7,
    max_new_tokens=1500
)

model = ChatHuggingFace(llm=llm)


class ResearchState(TypedDict):
    topic: str
    plan: str
    research: str
    report: str


def planner(state):
    response = model.invoke(
        f"""
        Create a research plan for:
        {state['topic']}

        Include:
        - Key concepts
        - Trends
        - Challenges
        - Future outlook
        """
    )

    return {"plan": response.content}


def researcher(state):
    response = model.invoke(
        f"""
        Topic:
        {state['topic']}

        Research Plan:
        {state['plan']}

        Generate detailed research notes.
        """
    )

    return {"research": response.content}


def writer(state):
    response = model.invoke(
        f"""
        Using the following research notes,
        write a professional report.

        Topic:
        {state['topic']}

        Research:
        {state['research']}
        """
    )

    return {"report": response.content}


graph = StateGraph(ResearchState)

graph.add_node("planner", planner)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)

graph.set_entry_point("planner")

graph.add_edge("planner", "researcher")
graph.add_edge("researcher", "writer")
graph.add_edge("writer", END)

app = graph.compile()
