
import os
import requests
import streamlit as st

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="JAI FIRST AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


# ==========================================
# 2. CUSTOM RGB THEME
# ==========================================

st.markdown("""
<style>

/* MAIN APPLICATION */

.stApp {
    background-color: rgb(16, 20, 38) !important;
    color: rgb(255, 255, 255) !important;
}

/* GLOBAL TEXT VISIBILITY */

.stApp p,
.stApp label,
.stApp li,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: rgb(255, 255, 255);
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background-color: rgb(23, 29, 51) !important;
    border-right: 1px solid rgb(48, 55, 80);
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: rgb(255, 255, 255) !important;
}

/* MAIN TITLE */

.main-title {
    font-size: 38px;
    font-weight: 800;
    background: linear-gradient(
        90deg,
        rgb(102, 88, 232),
        rgb(56, 189, 248)
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: rgb(180, 190, 215) !important;
    font-size: 16px;
}

/* FEATURE CARDS */

.custom-card {
    background-color: rgb(32, 43, 72);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid rgb(65, 80, 120);
    margin-bottom: 15px;
    min-height: 150px;
}

.custom-card h2 {
    color: rgb(56, 189, 248) !important;
}

.custom-card h4 {
    color: rgb(255, 255, 255) !important;
}

.custom-card p {
    color: rgb(190, 200, 220) !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        90deg,
        rgb(102, 88, 232),
        rgb(56, 189, 248)
    ) !important;

    color: rgb(255, 255, 255) !important;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 20px;
}

.stButton > button:hover {
    border: 1px solid rgb(56, 189, 248);
    color: white !important;
}

/* =====================================
   CHAT MESSAGE BACKGROUND
===================================== */

[data-testid="stChatMessage"] {
    background-color: rgb(32, 43, 72) !important;
    border: 1px solid rgb(65, 80, 120) !important;
    border-radius: 15px !important;
    padding: 18px !important;
    margin-bottom: 15px !important;
}

/* IMPORTANT: CHAT TEXT COLOR FIX */

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] div,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong,
[data-testid="stChatMessage"] em,
[data-testid="stChatMessage"] label {
    color: rgb(255, 255, 255) !important;
}

/* CHAT HEADINGS */

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3,
[data-testid="stChatMessage"] h4 {
    color: rgb(56, 189, 248) !important;
}

/* CHAT MARKDOWN */

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
    color: rgb(255, 255, 255) !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    color: rgb(255, 255, 255) !important;
    font-size: 16px;
    line-height: 1.8;
}

/* CHAT LINKS */

[data-testid="stChatMessage"] a {
    color: rgb(56, 189, 248) !important;
}

/* CODE BLOCK */

[data-testid="stChatMessage"] pre {
    background-color: rgb(16, 20, 38) !important;
    border: 1px solid rgb(65, 80, 120);
    border-radius: 10px;
}

[data-testid="stChatMessage"] code {
    color: rgb(56, 189, 248) !important;
}

/* =====================================
   CHAT INPUT FIX
===================================== */

[data-testid="stChatInput"] {
    background-color: rgb(32, 43, 72) !important;
    border: 1px solid rgb(65, 80, 120) !important;
    border-radius: 12px !important;
}

[data-testid="stChatInput"] textarea {
    color: rgb(255, 255, 255) !important;
    background-color: rgb(32, 43, 72) !important;
    caret-color: rgb(56, 189, 248) !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: rgb(190, 200, 220) !important;
    opacity: 1 !important;
}

/* INPUT FIELDS */

.stTextInput input {
    background-color: rgb(32, 43, 72) !important;
    color: white !important;
}

/* DIVIDER */

hr {
    border-color: rgb(48, 55, 80) !important;
}

/* SPINNER */

.stSpinner {
    color: rgb(56, 189, 248) !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. WEATHER TOOL
# ==========================================

@tool
def get_weather_info(location: str) -> str:
    """Get current weather information for a given location."""

    if not WEATHERSTACK_API_KEY:
        return "Weather API key is missing."

    try:

        response = requests.get(
            "https://api.weatherstack.com/current",
            params={
                "access_key": WEATHERSTACK_API_KEY,
                "query": location
            },
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        if "error" in data:
            return data["error"].get(
                "info",
                "Weather API error."
            )

        current = data.get("current")

        if not current:
            return "Weather information unavailable."

        temperature = current.get("temperature", "N/A")

        descriptions = current.get(
            "weather_descriptions", []
        )

        description = ", ".join(descriptions)

        humidity = current.get("humidity", "N/A")

        wind_speed = current.get("wind_speed", "N/A")

        return f"""
### Weather Information: {location}

- **Condition:** {description}
- **Temperature:** {temperature}°C
- **Humidity:** {humidity}%
- **Wind Speed:** {wind_speed} km/h
"""

    except requests.RequestException as e:

        return f"Weather request failed: {str(e)}"


# ==========================================
# 4. CREATE AI AGENT
# ==========================================

@st.cache_resource
def create_agent():

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing in .env")

    if not TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY is missing in .env")

    # GEMINI MODEL

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0
    )

    # TAVILY SEARCH TOOL

    search_tool = TavilySearchResults(
        max_results=3
    )

    # REGISTER TOOLS

    tools = [
        search_tool,
        get_weather_info
    ]

    # VALIDATE TOOLS

    for current_tool in tools:

        if not hasattr(current_tool, "name"):
            raise TypeError(
                f"Invalid tool: {current_tool}. "
                f"Expected a LangChain tool object."
            )

    # PROMPT TEMPLATE

    prompt = PromptTemplate.from_template("""
You are JAI AI, an intelligent assistant.

Answer questions accurately and clearly.

Use web search for current information.
Use weather tool for weather-related questions.
For general questions, answer directly.

Available tools:
{tools}

Use this format:

Question: {input}

Thought: Decide what information is needed.

Action: One of [{tool_names}]

Action Input: Input for the tool.

Observation: Result from the tool.

Thought: I now know the final answer.

Final Answer: Give a clear and helpful response.

{agent_scratchpad}
""")

    # CREATE REACT AGENT

    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=prompt
    )

    # AGENT EXECUTOR

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5
    )

    return agent_executor


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#A78BFA;'>🤖 JAI AI</h2>",
        unsafe_allow_html=True
    )

    st.caption("JAI Intelligent AI Assistant")

    st.divider()

    st.markdown("### 🚀 AI Capabilities")

    st.markdown("""
    - 🧠 Gemini AI Chat
    - 🌐 Real-time Web Search
    - 🌤️ Weather Information
    """)

    st.divider()

    st.markdown("### ⚙️ System Status")

    if GOOGLE_API_KEY:
        st.success("Gemini API configured")
    else:
        st.error("Gemini API key missing")

    if TAVILY_API_KEY:
        st.success("Tavily configured")
    else:
        st.error("Tavily API key missing")

    if WEATHERSTACK_API_KEY:
        st.success("Weather configured")
    else:
        st.warning("Weather API key missing")

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.caption("Powered by LangChain + Gemini")


# ==========================================
# 6. MAIN DASHBOARD
# ==========================================

st.markdown(
    '<div class="main-title">JAI AI ASSISTANT</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent companion for information, research and weather.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# 7. FEATURE CARDS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="custom-card">
        <h2>🧠</h2>
        <h4>AI Assistant</h4>
        <p>Ask questions and get intelligent answers.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="custom-card">
        <h2>🌐</h2>
        <h4>Web Search</h4>
        <p>Discover the latest information online.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="custom-card">
        <h2>🌤️</h2>
        <h4>Live Weather</h4>
        <p>Get weather information for any location.</p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 8. CHAT SESSION
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


st.markdown("## 💬 Chat with JAI AI")

st.caption("Ask anything. Your AI assistant is ready.")


# ==========================================
# 9. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"],
            unsafe_allow_html=False
        )


# ==========================================
# 10. USER INPUT
# ==========================================

user_prompt = st.chat_input(
    "Ask me anything... Search news, check weather, or ask a question."
)


# ==========================================
# 11. GENERATE AI RESPONSE
# ==========================================

if user_prompt:

    # SAVE USER MESSAGE

    st.session_state.messages.append({
        "role": "user",
        "content": user_prompt
    })

    # DISPLAY USER MESSAGE

    with st.chat_message("user"):

        st.markdown(user_prompt)

    # DISPLAY AI RESPONSE

    with st.chat_message("assistant"):

        try:

            with st.spinner("🤖 JAI AI is thinking..."):

                agent_executor = create_agent()

                result = agent_executor.invoke({
                    "input": user_prompt
                })

                answer = result.get(
                    "output",
                    "Sorry, I could not generate a response."
                )

                answer = str(answer)

            # DISPLAY ANSWER

            st.markdown(
                answer,
                unsafe_allow_html=False
            )

            # SAVE AI RESPONSE

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            error_message = f"Something went wrong: {str(e)}"

            st.error(error_message)

            # SHOW FULL ERROR FOR DEBUGGING

            with st.expander("Technical error details"):
                st.exception(e)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })
