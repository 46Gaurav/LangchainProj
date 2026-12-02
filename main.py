
from dotenv import load_dotenv
import os

from tavily import TavilyClient
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_ollama import ChatOllama


# Load API key from .env file
load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

# Connect to Tavily
tavily = TavilyClient(api_key=api_key)


# Create a tool for weather search
@tool
def search_weather(city: str) -> str:
    """Search the internet for weather information of a city."""

    # Search for the city's weather
    search_query = f"Current weather in {city}"

    search_result = tavily.search(query=search_query)

    # Get the search results
    weather_info = search_result["results"]

    return str(weather_info)


# Connect to the AI model
llm = ChatOllama(model="gemma3:270m")


# Give the tool to the AI agent
agent = create_agent(
    model=llm,
    tools=[search_weather]
)


# Take input from the user
user_input = input("Enter your weather query: ")


# Send the query to the AI agent
response = agent.invoke({
    "messages": [
        {"role": "user", "content": user_input}
    ]
})


# Display the final answer
print(response["messages"][-1].content)
