"""Entry point: `python -m jarvis` = text chat, `python -m jarvis --voice` = push-to-talk voice."""

import argparse


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m jarvis", description="Jarvis: a local assistant for this Mac.")
    parser.add_argument("--voice", action="store_true",
                        help="push-to-talk voice mode: Enter = start speaking, Enter = stop")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    if parse_args(argv).voice:
        from jarvis.core.voice_loop import main as voice_main   # STT/TTS are only loaded in voice mode
        voice_main()
    else:
        from jarvis.core.chat_loop import main as text_main
        text_main()


if __name__ == "__main__":
    main()
