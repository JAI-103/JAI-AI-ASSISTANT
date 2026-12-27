import os
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor

load_dotenv()
st.set_page_config(page_title='JAI AI Assistant', page_icon='🤖', layout='centered')

st.markdown('''<style>
.block-container {max-width: 850px; padding-top: 2rem;}
.hero {padding: 1.4rem; border-radius: 18px; background: linear-gradient(120deg,#1d4ed8,#7c3aed); color: white; margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0; font-size: 2rem;}
.hero p {margin: .4rem 0 0; color: #f1f5ff;}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🤖 JAI AI Assistant</h1><p>Ask questions • Search the web • Check the weather</p></div>', unsafe_allow_html=True)

@tool
def get_weather_info(location: str) -> str:
    """Get current weather for a city or location."""
    key = os.getenv('WEATHERSTACK_API_KEY')
    if not key:
        return 'Weather service is not configured.'
    try:
        response = requests.get('https://api.weatherstack.com/current', params={'access_key': key, 'query': location}, timeout=12)
        response.raise_for_status()
        data = response.json()
        if 'error' in data:
            return f"Weather service error: {data['error'].get('info', 'Unknown error')}"
        current = data.get('current')
        if not current:
            return 'Weather data unavailable for this location.'
        description = ', '.join(current.get('weather_descriptions', []))
        return f"Current weather in {location}: {description}; temperature {current.get('temperature', 'unknown')}°C."
    except requests.RequestException:
        return 'Weather service is temporarily unavailable.'

PROMPT = PromptTemplate.from_template('''You are JAI AI, a helpful assistant. Answer the actual user question directly and accurately.
For arithmetic and general knowledge, answer without tools when possible.
Use Tavily for recent news or information requiring current verification.
Use get_weather_info for current weather. Never invent live weather or news.
If a tool fails, explain that clearly. Do not merely introduce yourself.

Tools:
{tools}

Follow this format exactly:
Question: the user's question
Thought: decide whether a tool is necessary
Action: one of [{tool_names}]
Action Input: input for the tool
Observation: tool result
... (repeat as needed)
Thought: I now know the final answer
Final Answer: the direct answer

If no tool is necessary, go directly to Final Answer after Thought.

Question: {input}
Thought:{agent_scratchpad}''')

@st.cache_resource(show_spinner=False)
def build_agent():
    google_key = os.getenv('GOOGLE_API_KEY')
    tavily_key = os.getenv('TAVILY_API_KEY')
    if not google_key:
        raise ValueError('GOOGLE_API_KEY is missing in Render environment variables or your local .env file.')
    if not tavily_key:
        raise ValueError('TAVILY_API_KEY is missing in Render environment variables or your local .env file.')
    llm = ChatGoogleGenerativeAI(
        model=os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite'),
        google_api_key=google_key,
        temperature=0,
    )
    tools = [TavilySearchResults(max_results=3), get_weather_info]
    agent = create_react_agent(llm=llm, tools=tools, prompt=PROMPT, stop_sequence=False)
    return (llm, AgentExecutor(agent=agent, tools=tools, verbose=False,
                         handle_parsing_errors=True, max_iterations=5))

if 'messages' not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title('⚙️ JAI AI')
    st.caption('Gemini + Tavily + Weatherstack')
    if st.button('🧹 Clear conversation', use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption('🔐 Configure GOOGLE_API_KEY and TAVILY_API_KEY in Render. WEATHERSTACK_API_KEY enables live weather.')

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])

if user_question := st.chat_input('Ask JAI AI anything...'):
    st.session_state.messages.append({'role': 'user', 'content': user_question})
    with st.chat_message('user'):
        st.markdown(user_question)
    with st.chat_message('assistant'):
        with st.spinner('Thinking...'):
            try:
                llm, executor = build_agent()
                # Use the agent only when current information or weather tools are useful.
                q = user_question.lower()
                needs_tools = any(word in q for word in (
                    'weather', 'temperature', 'forecast', 'latest', 'today',
                    'current news', 'recent news', 'breaking news', 'search the web',
                ))
                if needs_tools:
                    result = executor.invoke({'input': user_question})
                    answer = str(result.get('output', '')).strip()
                else:
                    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
                    messages = [SystemMessage(content=(
                        'You are JAI AI. Answer the user question directly, clearly and accurately. '
                        'Do not greet, introduce yourself, or ask how you can help unless the user '
                        'only says hello. Do not append unrelated welcome messages.'
                    ))]
                    for old in st.session_state.messages[:-1][-6:]:
                        cls = HumanMessage if old['role'] == 'user' else AIMessage
                        messages.append(cls(content=old['content']))
                    messages.append(HumanMessage(content=user_question))
                    reply = llm.invoke(messages)
                    answer = str(reply.content).strip()
                answer = answer or 'No answer was returned. Please try again.'
            except Exception as exc:
                # Show the error class but avoid exposing API keys or other sensitive details.
                answer = f"Sorry, the request failed ({type(exc).__name__}). Check your model name, API keys, and Render logs."
            st.markdown(answer)
    st.session_state.messages.append({'role': 'assistant', 'content': answer})
