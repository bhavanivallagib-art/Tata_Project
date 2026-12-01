import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import mock_llm
from llm_client import call_llm

mock_llm.reset()

messages = [
    {
        "role": "user",
        "content": "Hello, please introduce yourself."
    }
]

try:
    response = call_llm(messages)

    print("\nLLM CLIENT TEST SUCCESSFUL!")
    print("\nResponse:")
    print(response)

except Exception as error:
    print("\nLLM CLIENT TEST FAILED!")
    print(error)