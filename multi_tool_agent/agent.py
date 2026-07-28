# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from .rag import search_knowledge

def get_weather(city: str) -> dict:
    """Retrieves the current weather report for a specified city.

    Args:
        city (str): The name of the city for which to retrieve the weather report.

    Returns:
        dict: status and result or error msg.
    """
    if city.lower() == "new york":
        return {
            "status": "success",
            "report": (
                "The weather in New York is sunny with a temperature of 25 degrees"
                " Celsius (77 degrees Fahrenheit)."
            ),
        }
    else:
        return {
            "status": "error",
            "error_message": f"Weather information for '{city}' is not available.",
        }


def get_current_time(city: str) -> dict:
    """Returns the current time in a specified city.

    Args:
        city (str): The name of the city for which to retrieve the current time.

    Returns:
        dict: status and result or error msg.
    """

    if city.lower() == "new york":
        tz_identifier = "America/New_York"
    else:
        return {
            "status": "error",
            "error_message": (
                f"Sorry, I don't have timezone information for {city}."
            ),
        }

    tz = ZoneInfo(tz_identifier)
    now = datetime.datetime.now(tz)
    report = (
        f'The current time in {city} is {now.strftime("%Y-%m-%d %H:%M:%S %Z%z")}'
    )
    return {"status": "success", "report": report}


def get_coursework_context(query: str) -> str:
    """Retrieves coursework evidence from the document knowledge base."""

    return search_knowledge(query)


root_agent = Agent(
    name="weather_time_agent",
    model=LiteLlm(
        model="ollama_chat/qwen3:0.6b",
        api_base="http://localhost:11434"
    ),
    description=(
        "Agent to answer questions about the time, weather, and coursework documents."
    ),
    instruction=(
        "You are a helpful agent who can answer user questions about the time, weather, and coursework documents. "
        "For any question about coursework, coursework strengths, coursework weaknesses, or any document stored in the documents folder, you MUST call get_coursework_context first and answer from the retrieved evidence. "
        "Do not say you lack access to the coursework if the retrieval tool is available. "
        "If the retrieved context is thin, give the best evidence-based answer and say what part of the document you used."
    ),
    tools=[get_weather, get_current_time, get_coursework_context],
)