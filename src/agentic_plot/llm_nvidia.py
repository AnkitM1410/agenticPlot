import os
from typing import Optional, Dict
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL")


class NvidiaLLM:
    """Simple wrapper around NVIDIA AI Endpoints using the official langchain-nvidia-ai-endpoints package.
    
    This class provides a simplified interface that matches our existing API surface while using
    the official ChatNVIDIA implementation underneath.
    """
    
    model_name: Optional[str]
    _chat_llm: ChatNVIDIA

    def __init__(self, model_name: Optional[str] = None):
        """Initialize the NVIDIA LLM wrapper.
        
        Args:
            model_name: Optional model name to use. Defaults to NVIDIA_MODEL from environment.
        """
        self.model_name = model_name or NVIDIA_MODEL
        if not NVIDIA_API_KEY:
            print("Warning: NVIDIA_API_KEY not set. NvidiaLLM will not work until configured.")
        self._chat_llm = ChatNVIDIA(model=self.model_name)

    def generate_text(self, prompt: str) -> str:
        """Generate text using the NVIDIA LLM.
        
        Args:
            prompt: The input prompt to send to the model.
            
        Returns:
            The generated text response.
        """
        if not NVIDIA_API_KEY:
            raise RuntimeError("NVIDIA_API_KEY not configured in environment")
        
        result = self._chat_llm.invoke(prompt)
        return result.content

    def predict(self, prompt: str) -> str:
        """Alias for generate_text to maintain backwards compatibility."""
        return self.generate_text(prompt)


# If LangChain is available, LangChain will call _call/_identifying_params methods.


def main():
    """Simple CLI test to verify the NvidiaLLM wrapper can be instantiated and called.

    Usage: python -m agentic_plot.llm_nvidia  (or run the file directly)
    """
    print("NvidiaLLM quick test")
    llm = NvidiaLLM(model_name=NVIDIA_MODEL)
    prompt = (
        "Please reply with a single short sentence confirming you are operational."
        "\nKeep the reply concise."
    )
    try:
        resp = llm.generate_text(prompt)
        print("LLM response:\n", resp)
    except RuntimeError as e:
        print("RuntimeError:", e)
        print("Make sure NVIDIA_API_KEY and NVIDIA_API_URL are set in your environment or .env file.")
    except Exception as e:
        print("Error calling NVIDIA LLM API:", e)


if __name__ == "__main__":
    main()
