# AI-Podcast-Analyzer-Hybrid-RAG-Pinecone-OpenAI-
An advanced AI-powered Podcast Intelligence System that automatically:  ✓ Fetches YouTube podcast transcripts ✓ Splits & embeds data using OpenAI Embeddings (text-embedding-3-large) ✓ Applies Hybrid RAG (Dense + BM25 Sparse Retrieval) ✓ Stores & retrieves context-efficiently using Pinecone Serverless ✓ Generates multiple LLM-driven content formats

## Existing app
Run the Streamlit app:

```bash
streamlit run podcast.py
```

## New: Agentic AI Trip Planner (Pune → Goa, 7 days)
This repository now includes an example **agentic AI system** in `agentic_trip_planner.py`.

### What makes it agentic?
- A planner loop asks an LLM to decide next steps.
- The model can call tools (`transport_options`, `stay_suggestions`, `day_wise_activity_bank`, `budget_estimate`).
- Tool outputs are fed back to the planner until a final answer is produced.

### Run it
1. Set your OpenAI API key.
2. Execute:

```bash
python agentic_trip_planner.py --people 2 --days 7 --model gpt-4o-mini
```

### Sample output structure
The script returns strict JSON with:
- `thought`
- `plan`
- `tool_calls`
- `final_answer` (final itinerary + recommendation + budget)

This is a reusable baseline to expand into a production-grade travel planner (e.g., live train/flight/hotel APIs, constraints, memory, re-planning).
