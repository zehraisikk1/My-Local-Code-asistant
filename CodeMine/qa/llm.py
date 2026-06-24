import requests
from typing import List, Dict, Any, Optional

class OllamaClient:
    def __init__(self, host: str = "http://localhost:11434"):
        self.host = host.rstrip('/')

    def is_available(self) -> bool:
        """Checks if local Ollama service is up and running."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=1.5)
            return response.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """Lists downloaded models in local Ollama service."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=2.0)
            if response.status_code == 200:
                data = response.json()
                models = [model['name'] for model in data.get('models', [])]
                # Strip out tag suffix if exists (e.g., ':latest')
                return models
            return []
        except Exception:
            return []

    def generate(self, model: str, prompt: str, system: Optional[str] = None) -> str:
        """Sends inference request to Ollama and returns completion."""
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False
        }
        if system:
            payload["system"] = system

        try:
            response = requests.post(f"{self.host}/api/generate", json=payload, timeout=30.0)
            if response.status_code == 200:
                return response.json().get('response', '')
            else:
                return f"Error: Ollama returned status code {response.status_code}"
        except requests.exceptions.Timeout:
            return "Error: Request to Ollama timed out. The model might be too large or slow for this CPU."
        except Exception as e:
            return f"Error: Failed to communicate with Ollama ({str(e)})"
