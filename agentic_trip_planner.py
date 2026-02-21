import argparse
import json
import os
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI


SYSTEM_PROMPT = """
You are an expert travel orchestrator agent.
Your job is to create a practical 7-day trip plan for Pune to Goa.
Think step-by-step and return STRICT JSON with these keys:
- "thought": short reasoning (1-2 lines)
- "plan": ordered list of action steps
- "tool_calls": list of tool calls where each item has: tool_name, arguments (object)
- "final_answer": include only when enough information is available to provide complete itinerary.
""".strip()


class ToolBox:
    """Local tools used by the planner agent."""

    @staticmethod
    def transport_options(origin: str, destination: str) -> Dict[str, Any]:
        return {
            "origin": origin,
            "destination": destination,
            "options": [
                {
                    "mode": "Bus",
                    "duration_hours": "10-12",
                    "cost_inr_per_person": "900-1800",
                    "notes": "Overnight sleeper buses available.",
                },
                {
                    "mode": "Train",
                    "duration_hours": "10-14",
                    "cost_inr_per_person": "500-2500",
                    "notes": "Book Konkan route early for confirmed seats.",
                },
                {
                    "mode": "Flight",
                    "duration_hours": "1.2",
                    "cost_inr_per_person": "3500-8500",
                    "notes": "Fastest option, can save one full day.",
                },
                {
                    "mode": "Self-drive car",
                    "duration_hours": "9-11",
                    "cost_inr_total": "7000-12000",
                    "notes": "Great flexibility, includes fuel+tolls estimate.",
                },
            ],
        }

    @staticmethod
    def stay_suggestions() -> Dict[str, Any]:
        return {
            "zones": [
                {
                    "name": "North Goa (Candolim/Calangute/Anjuna)",
                    "vibe": "Nightlife, busy beaches, easy rentals",
                    "budget_per_night_inr": "1500-5000",
                },
                {
                    "name": "South Goa (Palolem/Colva/Benaulim)",
                    "vibe": "Relaxed, scenic, family friendly",
                    "budget_per_night_inr": "2000-7000",
                },
            ]
        }

    @staticmethod
    def day_wise_activity_bank() -> Dict[str, Any]:
        return {
            "day_ideas": [
                "Arrival + local market + sunset beach walk",
                "North Goa beach hopping + Fort Aguada",
                "Water sports day (Baga/Calangute)",
                "Old Goa churches + Panaji latin quarter",
                "South Goa transfer + Palolem leisure",
                "Dudhsagar or spice plantation day trip",
                "Shopping + departure",
            ]
        }

    @staticmethod
    def budget_estimate(travel_mode: str, nights: int, people: int) -> Dict[str, Any]:
        per_person_transport = {
            "Bus": 1800,
            "Train": 2500,
            "Flight": 8500,
            "Self-drive car": 4500,
        }
        transport = per_person_transport.get(travel_mode, 2500) * people
        stay = 3000 * nights
        food_local = 1200 * people * (nights + 1)
        local_transport = 1000 * (nights + 1)
        activities = 2000 * people
        total = transport + stay + food_local + local_transport + activities
        return {
            "people": people,
            "nights": nights,
            "travel_mode": travel_mode,
            "estimated_total_inr": total,
            "breakdown": {
                "transport": transport,
                "stay": stay,
                "food": food_local,
                "local_transport": local_transport,
                "activities": activities,
            },
        }


TOOLS = {
    "transport_options": ToolBox.transport_options,
    "stay_suggestions": ToolBox.stay_suggestions,
    "day_wise_activity_bank": ToolBox.day_wise_activity_bank,
    "budget_estimate": ToolBox.budget_estimate,
}


def invoke_llm(messages: List[Dict[str, str]], model: str) -> Dict[str, Any]:
    llm = ChatOpenAI(model=model, temperature=0.2)
    response = llm.invoke(messages)
    content = response.content if hasattr(response, "content") else str(response)
    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM did not return valid JSON. Raw output:\n{content}"
        ) from exc


def run_agent(user_goal: str, model: str = "gpt-4o-mini", max_steps: int = 5) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_goal},
    ]

    for _ in range(max_steps):
        action = invoke_llm(messages, model=model)

        if action.get("final_answer"):
            return action

        tool_calls = action.get("tool_calls", [])
        tool_outputs = []
        for tc in tool_calls:
            tool_name = tc.get("tool_name")
            args = tc.get("arguments", {})
            if tool_name not in TOOLS:
                tool_outputs.append({"error": f"Unknown tool: {tool_name}"})
                continue
            output = TOOLS[tool_name](**args)
            tool_outputs.append({"tool": tool_name, "output": output})

        messages.append({"role": "assistant", "content": json.dumps(action)})
        messages.append({"role": "user", "content": f"Tool outputs: {json.dumps(tool_outputs)}"})

    return {
        "final_answer": "Could not complete planning within max_steps.",
        "plan": [],
        "tool_calls": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic Pune->Goa trip planner")
    parser.add_argument("--people", type=int, default=2)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("Please set OPENAI_API_KEY before running this script.")

    goal = (
        f"Plan a detailed {args.days}-day trip from Pune to Goa for {args.people} people. "
        "Return itinerary day by day, transport recommendation, stay zone suggestion,"
        " and a realistic budget estimate in INR."
    )

    result = run_agent(goal, model=args.model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
