import json
import logging
import os
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletion

# Type imports that should only be used during type checking
if TYPE_CHECKING:
    from openai.types.chat.chat_completion_message_param import (
        ChatCompletionMessageParam,
    )

load_dotenv()


class OpenAIReviewer:
    """
    A class for processing audio files and transcripts using OpenAI APIs.
    """

    # Default system prompt for the conversation with the model
    DEFAULT_SYSTEM_PROMPT = (
        "I have a voiceover timestamps file that includes the start and/or end "
        "times for each word in an educational script. The content is intended "
        "for students in grades 3 to 8. Your task is to analyze the pacing of "
        "the voiceover — how fast or slow the words are being spoken.\n\n"
        "Please evaluate the timing patterns with the following in mind:\n\n"
        "The delivery should be clear, steady, and easy for young students "
        "to follow.\n\n"
        "Identify if any sections are too fast — where words are spoken too close "
        "together, potentially overwhelming or confusing the listener.\n\n"
        "Identify if any sections are too slow — where there are long pauses "
        "between words or sentences, which may cause the student to lose focus.\n\n"
        "Look for inconsistent pacing, where sudden changes in speed may feel "
        "unnatural or disruptive.\n\n"
        "Do not suggest changes to the script or its content. Your job is to "
        "analyze the pacing based only on the timestamps.\n\n"
        "Provide a summary of your findings and highlight specific segments "
        "(using time ranges or word positions) where pacing issues occur, "
        "along with a short explanation of the issue in each case."
    )

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o",
        logger: logging.Logger | None = None,
    ):
        """
        Initialize the OpenAIAudio processor.

        Args:
            api_key (str, optional): OpenAI API key. If not provided, will look
                for OPENAI_API_KEY environment variable.
            model (str): OpenAI model to use for analysis.
            logger (logging.Logger, optional): Custom logger. If not provided,
                a default one will be created.
        """
        # Set API key
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key must be provided either through the constructor "
                "or as an environment variable OPENAI_API_KEY"
            )

        self.openai_client = OpenAI(api_key=self.api_key)
        self.model = model

        # Set up logging
        self.logger = logger or self._setup_default_logger()

    def _setup_default_logger(self) -> logging.Logger:
        """Set up and return a default logger."""
        logger_name = "OpenAIAudio"
        logger = logging.getLogger(logger_name)

        # Avoid duplicate handlers by checking if any StreamHandler already exists
        has_stream_handler = any(
            isinstance(handler, logging.StreamHandler) for handler in logger.handlers
        )

        # Only add a handler if none exists
        if not has_stream_handler and not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)

        # Prevent propagation to root logger to avoid duplication
        logger.propagate = False

        return logger

    def load_timestamps_file(self, file_path: str) -> dict[str, Any]:
        """
        Load and parse a voiceover_timestamps.json file.

        Args:
            file_path (str): Path to the voiceover_timestamps.json file

        Returns:
            Dict[str, Any]: Parsed JSON content
        """
        try:
            with open(file_path, encoding="utf-8") as f:
                timestamps_data = json.load(f)

            self.logger.debug(f"Successfully loaded timestamps file: {file_path}")
            return timestamps_data  # type: ignore  # json.load returns Any but we know it's Dict[str, Any]
        except (json.JSONDecodeError, FileNotFoundError) as e:
            self.logger.error(f"Error loading timestamps file {file_path}: {e!s}")
            raise

    def process_voiceover_timestamps(
        self, output_dir: str, file_name: str
    ) -> ChatCompletion | dict[str, str]:
        """
        Process a voiceover_timestamps.json file and get analysis from OpenAI.

        Args:
            output_dir (str): Directory containing timestamps file
            file_name (str): Base name of file without extension

        Returns:
            Union[ChatCompletion, Dict[str, str]]: OpenAI response or error dict
        """
        # Load and extract transcript
        timestamps_file = os.path.join(output_dir, f"{file_name}_timestamps.json")
        timestamps_data = self.load_timestamps_file(timestamps_file)
        transcript = json.dumps(timestamps_data)

        if not transcript:
            self.logger.error(f"No transcript found in {timestamps_file}")
            return {"error": "No transcript found in timestamps file"}

        # Prepare messages for OpenAI API
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.DEFAULT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Here is the transcript to analyze:\n\n{transcript}",
            },
        ]

        try:
            self.logger.info(
                f"Sending request to OpenAI for analysis using model {self.model}"
            )
            response = self.openai_client.chat.completions.create(
                model=self.model,
                messages=cast("list[ChatCompletionMessageParam]", messages),
                max_tokens=1000,
                temperature=0.3,
            )
            content = response.choices[0].message.content
            if content is not None:
                reviewer_response_file = f"{file_name}_reviewer_response.txt"
                output_file = os.path.join(output_dir, reviewer_response_file)
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(content)
                self.logger.info("Successfully received response from OpenAI")
            else:
                self.logger.warning("No content received from OpenAI")
            return response
        except Exception as e:
            self.logger.error(f"Error calling OpenAI API: {e!s}")
            raise
