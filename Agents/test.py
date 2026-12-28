# from langchain_ollama import OllamaLLM

# try:
#     model = OllamaLLM(model="llama3.2")
#     result = model.invoke("Hello, how are you?")
#     print(result)
# except Exception as e:
#     print(f"Error: {e}")


import MetaTrader5 as mt5

# Connect to MT5
if mt5.initialize(login=0, password="REDACTED", server="MetaQuotes-Demo"):
    print("Connected successfully")
    info = mt5.terminal_info()
    print(f"Terminal info: {info}")
    mt5.shutdown()
else:
    print(f"Connection failed: {mt5.last_error()}")