from datetime import datetime
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from copilot import ask


class State(TypedDict, total=False):
    machine: str
    torque: float
    wear: float
    risk: float
    findings: list
    answer: str
    sources: list
    report: str
    decision: str
    saved_to: str


def analyze(state):
    findings = []
    if state["torque"] > 50 or state["torque"] < 20:
        findings.append(f"abnormal torque ({state['torque']} Nm)")
    if state["wear"] > 150:
        findings.append(f"high tool wear ({state['wear']} min)")
    if not findings:
        findings.append("no single sensor is clearly abnormal; the risk comes from the model's combined view")
    return {"findings": findings}


def retrieve(state):
    question = f"Machine {state['machine']}: " + "; ".join(state["findings"]) + ". What should be checked?"
    answer, sources = ask(question)
    return {"answer": answer, "sources": sources}


def draft(state):
    report = f"""MAINTENANCE REPORT
Machine: {state['machine']}
Failure risk: {state['risk']}%
Findings: {'; '.join(state['findings'])}

Suggested checks (from sample SOPs):
{state['answer']}

Sources: {', '.join(state['sources'])}
Status: PENDING TECHNICIAN APPROVAL"""
    return {"report": report}


def approval(state):
    """Workflow yahan ruk jata hai jab tak technician approve ya reject na kare."""
    decision = interrupt({"report": state["report"]})
    decision = "approved" if decision == "approve" else "rejected"
    report = state["report"].replace("PENDING TECHNICIAN APPROVAL", f"{decision.upper()} by technician")
    return {"decision": decision, "report": report}


def save(state):
    folder = Path("reports") / state["decision"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{state['machine']}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    path.write_text(state["report"], encoding="utf-8")
    return {"saved_to": str(path)}


def build_app():
    graph = StateGraph(State)
    for name, fn in [("analyze", analyze), ("retrieve", retrieve), ("draft", draft),
                     ("approval", approval), ("save", save)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "retrieve")
    graph.add_edge("retrieve", "draft")
    graph.add_edge("draft", "approval")
    graph.add_edge("approval", "save")
    graph.add_edge("save", END)
    return graph.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    app = build_app()
    config = {"configurable": {"thread_id": "demo-1"}}
    first = app.invoke({"machine": "M-103", "torque": 70.0, "wear": 139, "risk": 89.6}, config)
    print(first["__interrupt__"][0].value["report"])
    choice = input("\nApprove? (approve/reject): ").strip()
    final = app.invoke(Command(resume=choice), config)
    print("Saved:", final["saved_to"])
