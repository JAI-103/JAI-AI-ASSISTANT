conda create -n langagent python=3.11 -y

conda activate langagent

pip install -r requirement.txt

Create a `.env` file in the project or `research` folder:

```text
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
WEATHERSTACK_API_KEY=your_weatherstack_api_key
```

Do not place API keys directly in notebook source code or commit `.env` files.