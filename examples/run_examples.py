"""Runs the questions in ``questions.json`` against the sample dataset and writes the
answers to ``RESULTS.md``. Needs OPENAI_API_KEY in `.env`; uses no data but the sample.

    uv run python examples/run_examples.py
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from procure_assistant.config import get_settings
from procure_assistant.sample.ask import ask_all

HERE = Path(__file__).parent
USERS = {"qs": "QS user", "procurement": "Procurement user", "admin": "Administrator (both agents)"}


def main() -> None:
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    settings = get_settings()
    results = asyncio.run(ask_all(questions, settings=settings))
    lines = [
        "# Example questions and answers", "",
        "Every answer below was produced by the assistant from the **sample dataset** only "
        "(`procure_assistant/sample/data`). All projects, vendors, people and figures are invented.", "",
        f"- Generated: {time.strftime('%Y-%m-%d')}", f"- Model: {settings.openai_model}",
        f"- Questions: {len(results)}", f"- Tokens used: {sum(r['tokens'] for r in results):,}", "",
        "Answers vary a little from run to run. Regenerate with `uv run python examples/run_examples.py`.", "",
    ]
    for number, result in enumerate(results, start=1):
        lines += [f"## {number}. {result['question']}", "",
                  f"*Asked as: {USERS[result['as']]}. Agents: {', '.join(result['agents']) or 'none'}. "
                  f"Tools: {', '.join(dict.fromkeys(result['tools'])) or 'none'}. "
                  f"{result['tokens']:,} tokens, {result['seconds']} s.*", ""]
        if result["error"]:
            lines += [f"**Error:** {result['error']}", ""]
        lines += [result["answer"] or "(no answer)", ""]
        lines += [f"> Notice: {notice}\n" for notice in result["notices"]]
    (HERE / "RESULTS.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {HERE / 'RESULTS.md'} ({len(results)} answers)")


if __name__ == "__main__":
    main()
