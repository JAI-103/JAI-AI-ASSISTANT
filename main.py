
import os
import certifi
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
import requests

from langchain.agents import create_react_agent, AgentExecutor
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
weatherstack_api_key = os.getenv("WEATHERSTACK_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("Set GOOGLE_API_KEY in the .env file")
if not TAVILY_API_KEY:
    raise ValueError("Set TAVILY_API_KEY in the .env file")
search_tool = TavilySearchResults(max_results=3)
result = search_tool.invoke("What is the latest news on AI?")
result
# ===========================================
# LLM
#============================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
)
llm.invoke("tell me a joke ?")
from langchain_core.prompts import PromptTemplate
prompt = PromptTemplate.from_template(
    """Answer the question using the tools when helpful.

Available tools:
{tools}

Use this format:
Question: the question to answer
Thought: your reasoning about what to do
Action: one of [{tool_names}]
Action Input: the input for the action
Observation: the result of the action
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now know the final answer
Final Answer: the answer to the question

Question: {input}
Thought:{agent_scratchpad}"""
)

@tool
def get_weather_info(location: str) -> str:
    """Get the current weather information for a given location."""
    weatherstack_api_key = os.getenv("WEATHERSTACK_API_KEY")
    if not weatherstack_api_key:
        return "WEATHERSTACK_API_KEY is not set in the .env file."

    response = requests.get(
        "http://api.weatherstack.com/current",
        params={"access_key": weatherstack_api_key, "query": location},
        timeout=10,
    )
    if response.status_code != 200:
        return f"Could not retrieve weather information for {location}: HTTP {response.status_code}."

    data = response.json()
    if "error" in data:
        return f"Could not retrieve weather information for {location}: {data['error'].get('info', 'Unknown API error')}"
    if "current" not in data:
        return f"Could not retrieve weather information for {location}."

    temperature = data["current"]["temperature"]
    weather_descriptions = data["current"]["weather_descriptions"]
    description = ", ".join(weather_descriptions)
    return f"The current weather in {location} is {description} with a temperature of {temperature}°C."
tools = [search_tool, get_weather_info]
# create the agent
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
    
)
#===========================================
# AGENT EXECUTOR
#===========================================
agent_executor = AgentExecutor.from_agent_and_tools(agent=agent, tools=tools, verbose=True)
#===========================================
# run the agent executor
#===========================================
result = agent_executor.invoke(
    {
        "input": "Fin the capital of india "
        "and the current weather in New Delhi."
     
     })

#===========================================
# print the result
#===========================================
print(result)