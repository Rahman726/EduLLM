"""HTTP and service tests for the local EduLLM browser testing interface."""

from http.server import ThreadingHTTPServer
import json
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from webapp.server import InferenceService, create_server


class WebInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = InferenceService()
        cls.server = create_server(cls.service, port=0)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.base_url = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def _request(self, path: str, payload: dict | None = None) -> tuple[int, dict | bytes]:
        data = None
        headers = {}
        method = "GET"
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            method = "POST"
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=20) as response:
                content = response.read()
                if response.headers.get_content_type() == "application/json":
                    return response.status, json.loads(content)
                return response.status, content
        except HTTPError as error:
            content = error.read()
            return error.code, json.loads(content)

    def test_status_reports_loaded_checkpoint_step_and_cpu(self) -> None:
        status, payload = self._request("/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(payload["checkpoint"], "edullm_step_000100.pt")
        self.assertEqual(payload["training_step"], 100)
        self.assertEqual(payload["device"], "cpu")
        self.assertEqual(payload["vocab_size"], 75)

    def test_expanded_checkpoint_and_model_dimensions_match_vocabulary(self) -> None:
        model = self.service.model
        self.assertEqual(len(self.service.tokenizer.vocab), 75)
        self.assertEqual(tuple(model.embeddings.token_embedding.embedding.weight.shape), (75, 32))
        self.assertEqual(tuple(model.output_projection.weight.shape), (75, 32))
        self.assertEqual(tuple(model.output_projection.bias.shape), (75,))

    def test_page_and_assets_are_served_locally(self) -> None:
        for path in ("/", "/styles.css", "/app.js"):
            with self.subTest(path=path):
                status, content = self._request(path)
                self.assertEqual(status, 200)
                self.assertTrue(content)

    def test_valid_prompt_works_with_every_decoding_strategy(self) -> None:
        for strategy in ("greedy", "temperature", "top_k"):
            with self.subTest(strategy=strategy):
                status, payload = self._request(
                    "/api/generate",
                    {
                        "prompt": "hello",
                        "decoding_strategy": strategy,
                        "max_new_tokens": 2,
                        "random_seed": 11,
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(payload["generated_text"].startswith("hello"))
                self.assertEqual(len(payload["continuation"]), 2)
                self.assertEqual(payload["decoding_strategy"], strategy)

    def test_uppercase_question_prompt_generates_without_unknown_character_error(self) -> None:
        status, payload = self._request(
            "/api/generate",
            {
                "prompt": "What is computer science?",
                "decoding_strategy": "greedy",
                "max_new_tokens": 3,
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["generated_text"].startswith("What is computer science?"))
        self.assertEqual(len(payload["continuation"]), 3)

    def test_empty_prompt_returns_clear_error(self) -> None:
        for prompt in ("", "   "):
            with self.subTest(prompt=prompt):
                status, payload = self._request("/api/generate", {"prompt": prompt})
                self.assertEqual(status, 400)
                self.assertIn("prompt must not be empty", payload["error"])

    def test_unsupported_character_returns_tokenizer_error(self) -> None:
        status, payload = self._request(
            "/api/generate", {"prompt": "hello🙂", "decoding_strategy": "greedy"}
        )
        self.assertEqual(status, 400)
        self.assertIn("unknown character", payload["error"])

    def test_invalid_decoding_parameters_return_clear_errors(self) -> None:
        invalid = (
            {"prompt": "hello", "decoding_strategy": "other"},
            {"prompt": "hello", "decoding_strategy": "temperature", "temperature": 0},
            {"prompt": "hello", "decoding_strategy": "top_k", "top_k": 1000},
        )
        for payload in invalid:
            with self.subTest(payload=payload):
                status, result = self._request("/api/generate", payload)
                self.assertEqual(status, 400)
                self.assertIn("error", result)

    def test_invalid_json_is_reported(self) -> None:
        request = Request(
            self.base_url + "/api/generate",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(request, timeout=20)
        payload = json.loads(raised.exception.read())
        self.assertEqual(raised.exception.code, 400)
        self.assertIn("invalid JSON", payload["error"])

    def test_repeated_prompts_reuse_one_loaded_model(self) -> None:
        with patch("webapp.server.load_trained_model", return_value=(
            self.service.model, self.service.tokenizer, self.service.info
        )) as loader:
            service = InferenceService()
            service.generate({"prompt": "hello", "max_new_tokens": 1})
            service.generate({"prompt": "hello", "max_new_tokens": 1})
            loader.assert_called_once()

    def test_server_rejects_non_local_bind_address(self) -> None:
        with self.assertRaisesRegex(ValueError, "only to localhost"):
            create_server(self.service, host="0.0.0.0", port=0)


if __name__ == "__main__":
    unittest.main()
