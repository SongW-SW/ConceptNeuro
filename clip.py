"""Minimal CLIP zero-shot example using the Replicate API.

Set the REPLICATE_API_TOKEN environment variable before running:

    export REPLICATE_API_TOKEN=<your token>
    python clip.py path/to/image.png "A photo of a brain MRI"
"""

import os
import sys

import replicate


def main():
    if "REPLICATE_API_TOKEN" not in os.environ:
        raise SystemExit(
            "REPLICATE_API_TOKEN is not set. Export it before running clip.py."
        )

    image_path = sys.argv[1] if len(sys.argv) > 1 else "example.png"
    text_prompt = sys.argv[2] if len(sys.argv) > 2 else "A photo of a brain MRI"

    with open(image_path, "rb") as fh:
        output = replicate.run(
            "openai/clip",
            input={"image": fh, "text": text_prompt},
        )
    print(output)


if __name__ == "__main__":
    main()
