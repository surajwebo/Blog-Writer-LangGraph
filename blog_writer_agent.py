import operator
from typing import TypedDict, Annotated, List
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

#from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

import os
from dotenv import load_dotenv
load_dotenv()

print(os.getenv("OPENAI_API_KEY"))

class Task(BaseModel):
    id: int
    title: str #= Field(..., min_length=5, description="Title must be at least 5 characters long")
    brief: str = Field(..., min_length=50, description="What to cover")
    

class Plan(BaseModel):
    blog_title: str
    tasks: List[Task]


class State(TypedDict):
    topic: str
    plan: str
    #reducer: results from workers get concatenated automatically
    #sections: str
    sections: Annotated[list[str], operator.add]
    final: str
    
    
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

def orchestrator(state: State) -> dict:
    plan = llm.with_structured_output(Plan).invoke(
        [
            SystemMessage(
                """
                You are a planner.
                Create a blog plan with 5-7 sections on the following topic.
                """
            ), 
            HumanMessage(content=f"Topic: {state['topic']}")
        ]
    )
    return {"plan": plan}

def fanout(state: State):
    return [
        Send(
            "worker",
            {
                "task": task,
                "topic": state["topic"],
                "plan": state["plan"]
            }
        )
        for task in state["plan"].tasks
    ]

def worker(payload: dict) -> dict:
    task = payload["task"]
    topic = payload["topic"]
    plan = payload["plan"]
        
    blog_title = plan.blog_title

    section_md = llm.invoke(
            [
                SystemMessage(
                    """
                    Write one clean Markdown section.
                    """
                ),
                HumanMessage(content=(
                    f"""
                    Blog: {blog_title} \n
                    Topic: {topic} \n\n
                    Section: {task.title} \n
                    Brief: {task.brief} \n\n
                    Return only the section content in Markdown.\n\n
                    """
                ))
            ]
        ).content.strip()

    return {"sections": [section_md]}
        

from pathlib import Path

def reducer(state: State) -> dict:
    title = state["plan"].blog_title
    body = "\n\n".join(state["sections"]).strip()

    final_md = f"# {title}\n\n{body}\n"

    # ---- save to file ----
    filename = title.lower().replace(" ", "_") + ".md"
    output_path = Path(filename)
    output_path.write_text(final_md, encoding="utf-8")

    return {"final": final_md}


graph = StateGraph(State)
graph.add_node("orchestrator", orchestrator)
graph.add_node("worker", worker)
graph.add_node("reducer", reducer)


graph.add_edge(START, "orchestrator")
graph.add_conditional_edges("orchestrator", fanout, ["worker"])
graph.add_edge("worker", "reducer")
graph.add_edge("reducer", END)

app = graph.compile()


#out = app.invoke({"topic": "Write a blog on Self Attention", "sections": []})
out = app.invoke({"topic": f"Write a blog on {input('Enter the topic: ')}", "sections": []})
print(out)