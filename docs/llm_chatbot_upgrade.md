# Upgrading the Bonus AI Chat Assistant to a True LLM

The dashboard's Page 10 ("AI Assistant") currently uses rule-based pattern
matching against the dataset (works fully offline, no API key needed).
To upgrade it to a genuine LLM-backed assistant using the Anthropic API:

```python
import anthropic

client = anthropic.Anthropic(api_key="YOUR_API_KEY")

def answer_query_llm(query: str, df, city_stats: dict) -> str:
    # Build a compact context block from the platform's own data,
    # so the LLM answers grounded in real numbers rather than guessing
    context = f"""
    You are an investment assistant for an Indian real estate platform.
    Answer using ONLY the data below. Be concise (2-4 sentences).

    Relevant statistics:
    {city_stats}
    """
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        system=context,
        messages=[{"role": "user", "content": query}],
    )
    return response.content[0].text
```

Where `city_stats` is built dynamically per-query, e.g.:

```python
def build_context(query, df):
    # extract mentioned city/BHK with the same matching logic as the
    # rule-based version, then summarize relevant rows
    ...
    return {
        "city": city, "avg_price_lakhs": ..., "avg_roi": ...,
        "risk_category": ..., "recommendation": ...,
    }
```

This keeps the LLM grounded in the platform's actual numbers (avoiding
hallucinated prices) while letting it phrase answers more naturally and
handle a wider range of free-form questions than the rule-based matcher.

**Note**: requires an Anthropic API key and a billing-enabled account;
not required for the core project deliverable, which works fully offline.
