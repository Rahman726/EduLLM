"""Local-only HTTP wrapper around EduLLM's existing inference pipeline."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlsplit

from model.generation import generate_text, load_generation_config, validate_generation_config
from model.inference import load_trained_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 16_384
ACTIVE_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "expanded_vocabulary" / "edullm_step_000100.pt"
ACTIVE_VOCABULARY = PROJECT_ROOT / "data" / "vocab_training_ready.json"
ACTIVE_MODEL_CONFIG = PROJECT_ROOT / "config" / "model_config_extended.json"


class InferenceService:
    """Own one loaded model and serve repeated generation requests from it."""

    def __init__(self) -> None:
        self.model, self.tokenizer, self.info = load_trained_model(
            ACTIVE_CHECKPOINT.parent,
            ACTIVE_VOCABULARY,
            ACTIVE_MODEL_CONFIG,
        )
        selected_checkpoint = Path(self.info["checkpoint_path"]).resolve()
        if selected_checkpoint != ACTIVE_CHECKPOINT.resolve():
            raise RuntimeError(
                "the active inference loader selected an unexpected checkpoint: "
                f"{selected_checkpoint}; expected {ACTIVE_CHECKPOINT}"
            )
        self._validate_loaded_model_dimensions()
        self.settings = load_generation_config(
            str(PROJECT_ROOT / "config" / "generation_config.json"),
            vocab_size=len(self.tokenizer.vocab),
        )
        self._generation_lock = threading.Lock()

    def _validate_loaded_model_dimensions(self) -> None:
        """Confirm the selected model, config, and tokenizer form one matching set."""
        vocabulary_size = len(self.tokenizer.vocab)
        config = self.model.config
        embedding_dim = config["embedding_dim"]
        if config["vocab_size"] != vocabulary_size:
            raise ValueError(
                f"model vocab_size {config['vocab_size']} does not match vocabulary size "
                f"{vocabulary_size}"
            )
        if self.info["model_config"]["vocab_size"] != vocabulary_size:
            raise ValueError("checkpoint config vocabulary size does not match tokenizer")

        expected_shapes = {
            "token embedding": (
                self.model.embeddings.token_embedding.embedding.weight,
                (vocabulary_size, embedding_dim),
            ),
            "output projection": (
                self.model.output_projection.weight,
                (vocabulary_size, embedding_dim),
            ),
        }
        for layer_name, (weight, expected_shape) in expected_shapes.items():
            if tuple(weight.shape) != expected_shape:
                raise ValueError(
                    f"{layer_name} shape {tuple(weight.shape)} does not match "
                    f"configured shape {expected_shape}"
                )
        if tuple(self.model.embeddings.position_embedding.embedding.weight.shape) != (
            config["block_size"], embedding_dim
        ):
            raise ValueError("positional embedding dimensions do not match model config")
        if self.model.output_projection.bias is not None and tuple(
            self.model.output_projection.bias.shape
        ) != (vocabulary_size,):
            raise ValueError("output projection bias does not match vocabulary size")

    def status(self) -> dict[str, Any]:
        """Return the checkpoint identity and runtime device shown by the UI."""
        return {
            "checkpoint": Path(self.info["checkpoint_path"]).name,
            "training_step": self.info["training_step"],
            "device": "cpu",
            "vocab_size": len(self.tokenizer.vocab),
        }

    def generate(self, request_data: Any) -> dict[str, Any]:
        """Validate a JSON request and generate text using the loaded model."""
        if not isinstance(request_data, dict):
            raise ValueError("request body must be a JSON object")
        prompt = request_data.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        generation_config = dict(self.settings)
        for key in ("decoding_strategy", "max_new_tokens", "temperature", "top_k", "random_seed"):
            if key in request_data:
                generation_config[key] = request_data[key]
        checked = validate_generation_config(generation_config, len(self.tokenizer.vocab))

        with self._generation_lock:
            full_text = generate_text(
                self.model,
                self.tokenizer,
                prompt,
                max_new_tokens=checked["max_new_tokens"],
                decoding_strategy=checked["decoding_strategy"],
                temperature=checked["temperature"],
                top_k=checked["top_k"],
                random_seed=checked["random_seed"],
            )
        return {
            "generated_text": full_text,
            "continuation": full_text[len(prompt):],
            "decoding_strategy": checked["decoding_strategy"],
        }


def make_request_handler(service: InferenceService) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP handler that shares the already-loaded service instance."""

    class EduLLMRequestHandler(BaseHTTPRequestHandler):
        server_version = "EduLLMLocal/1.0"

        def _send_bytes(self, status_code: int, content_type: str, content: bytes) -> None:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status_code, "application/json; charset=utf-8", encoded)

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API name
            request_path = urlsplit(self.path).path
            if request_path == "/api/status":
                self._send_json(200, service.status())
                return
            static_files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            }
            target = static_files.get(request_path)
            if target is None:
                self._send_json(404, {"error": "not found"})
                return
            filename, content_type = target
            try:
                content = (WEB_ROOT / filename).read_bytes()
            except OSError as error:
                self._send_json(500, {"error": f"could not read interface asset: {error}"})
                return
            self._send_bytes(200, content_type, content)

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API name
            if urlsplit(self.path).path != "/api/generate":
                self._send_json(404, {"error": "not found"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Content-Length must be an integer"})
                return
            if content_length <= 0:
                self._send_json(400, {"error": "request body must contain JSON"})
                return
            if content_length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "request body is too large"})
                return
            try:
                request_data = json.loads(self.rfile.read(content_length).decode("utf-8"))
                response = service.generate(request_data)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                self._send_json(400, {"error": f"invalid JSON request: {error}"})
                return
            except (TypeError, ValueError, FloatingPointError) as error:
                self._send_json(400, {"error": str(error)})
                return
            except Exception as error:  # Return generation failures clearly to the browser.
                self._send_json(500, {"error": f"generation failed: {error}"})
                return
            self._send_json(200, response)

        def log_message(self, format: str, *args: Any) -> None:
            """Keep the terminal output focused on the startup address and errors."""

    return EduLLMRequestHandler


def create_server(
    service: InferenceService,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Build a threaded local HTTP server around one inference service."""
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("EduLLM browser testing server may bind only to localhost")
    return ThreadingHTTPServer((host, port), make_request_handler(service))


def main() -> None:
    """Load EduLLM once and start the browser testing interface."""
    service = InferenceService()
    server = create_server(service)
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"EduLLM testing interface: {address}")
    print(
        f"Loaded {service.status()['checkpoint']} (training step "
        f"{service.status()['training_step']}) on CPU. Press Ctrl+C to stop."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping EduLLM testing interface.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
