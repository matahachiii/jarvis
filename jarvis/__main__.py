"""Entry point: `python -m jarvis` = text chat, `--voice` = push-to-talk voice, `--listen` = always on ("Hey Jarvis")."""

import argparse


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m jarvis", description="Jarvis: a local assistant for this Mac.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--voice", action="store_true",
                      help="push-to-talk voice mode: Enter = start speaking, Enter = stop")
    mode.add_argument("--listen", action="store_true",
                      help='always-on voice mode: say "Hey Jarvis", then your question (no keys)')
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.listen:
        from jarvis.core.listen_loop import main as listen_main   # wake word, VAD, STT, TTS: listen mode only
        listen_main()
    elif args.voice:
        from jarvis.core.voice_loop import main as voice_main     # STT/TTS are only loaded in voice mode
        voice_main()
    else:
        from jarvis.core.chat_loop import main as text_main
        text_main()


if __name__ == "__main__":
    main()
