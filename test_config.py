import os
import unittest
from unittest.mock import patch

import lily


class ConfigurationTests(unittest.TestCase):
    def test_environment_configuration_is_passed_to_runtime(self):
        environment = {
            "LILY_MODEL": "qwen2.5:7b",
            "LILY_OLLAMA_URL": "http://ollama:11434/api/chat",
            "LILY_OLLAMA_TIMEOUT": "45",
            "LILY_TEMPERATURE": "0.25",
            "LILY_MAX_OUTPUT_TOKENS": "321",
            "LILY_DATABASE": "/tmp/lily-test.db",
        }
        with patch.dict(os.environ, environment, clear=True), \
                patch("lily.run_cli") as run_cli, patch("lily.signal.signal"):
            self.assertEqual(lily.main(["--no-speech"]), 0)
        kwargs = run_cli.call_args.kwargs
        self.assertEqual(kwargs["db_path"], "/tmp/lily-test.db")
        self.assertEqual(kwargs["ollama"].model, "qwen2.5:7b")
        self.assertEqual(kwargs["ollama"].url, "http://ollama:11434/api/chat")
        self.assertEqual(kwargs["ollama"].timeout, 45)
        self.assertEqual(kwargs["ollama"].temperature, 0.25)
        self.assertEqual(kwargs["ollama"].max_tokens, 321)

    def test_invalid_configuration_is_rejected_before_runtime(self):
        with patch("lily.run_cli") as run_cli:
            with self.assertRaises(SystemExit):
                lily.main(["--temperature", "3"])
        run_cli.assert_not_called()


if __name__ == "__main__":
    unittest.main()
