import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint , ChatHuggingFace
from langchain_core.messages import ToolMessage
import json

load_dotenv()
SERVERS ={
    "math":{
        "transport" : "stdio",
        "command": "uv",
        "args": [
            "run",
            "fastmcp",
            "run",
            "D:/dl/langchain/test_remote-server/main.py"
        ]
    },
    # "expense": {
    #     "transport": "streamable_http",  # if this fails, try "sse"
    #     "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
    # },
    # "manim-server": {
    #     "transport": "stdio",
    #     "command": "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
    #     "args": [
    #     "/Users/nitish/desktop/manim-mcp-server/src/manim_server.py"
    #   ],
    #     "env": {
    #     "MANIM_EXECUTABLE": "/Library/Frameworks/Python.framework/Versions/3.11/bin/manim"
    #   }
    }
}

async def main():
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()
    # print(tools)
    named_tools={}

    # named_tools ={name: tool}
    for tool in tools :
        named_tools[tool.name] = tool 
    # print(named_tool)
    llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7,
    )
    llm = ChatHuggingFace(llm=llm)
    llm_with_tools = llm.bind_tools(tools)


    prompt ="what is the product of 4 and 6 using the math tool ?"
    response =await llm_with_tools.ainvoke(prompt)

    if not getattr(response, "tool_calls", None ):
        print("\nLLM Reply:" , response.content)
        return

    # for multiple tool call 
    tool_messages = []
    for tc in response.tool_calls:
        selected_tool = tc["name"]
        selected_tool_args = tc.get("args") or {}
        selected_tool_id = tc["id"]

        result = await named_tools[selected_tool].ainvoke(selected_tool_args)
        tool_messages.append(ToolMessage(tool_call_id=selected_tool_id, content=json.dumps(result)))

    # selected_tool =response.tool_calls[0]["name"]
    # print(selected_tool)
    # selected_args =response.tool_calls[0]["args"]
    # print(selected_args)
    # selected_tool_id =response.tool_calls[0]["id"]
    # tool_result =  await named_tools[selected_tool].ainvoke(selected_args)
    # print(f"tool result :{tool_result}")
    # tool_message =ToolMessage(content=tool_result , tool_call_id = selected_tool_id)


    final_response = await llm_with_tools.ainvoke([prompt, response, *tool_messages])
    print(final_response.content)

if __name__ == '__main__' :
    asyncio.run(main())

