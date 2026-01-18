"""Command-line interface for Themis GRACE architecture."""

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def main():
    """Main entry point for the Themis CLI."""
    from themis.utils.logging import setup_logging

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set.")
        print("Please set it in your .env file or environment.")
        sys.exit(1)

    setup_logging(level=os.getenv("LOG_LEVEL", "INFO"))

    # Import here to avoid circular imports
    from themis.core.governor import create_therapai_governor

    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║           THEMIS - Neuro-Symbolic AI Containment              ║")
    print("║              GRACE Architecture Interactive Mode              ║")
    print("╚═══════════════════════════════════════════════════════════════╝")
    print()

    governor = create_therapai_governor()
    print(f"Initialized with {len(governor.mm.theory.rules)} moral rules")
    print("Commands: /theory, /status, /reset, /quit")
    print()

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() == "/quit":
                print("Goodbye!")
                break
            elif user_input.lower() == "/theory":
                print(governor.get_theory_summary())
                continue
            elif user_input.lower() == "/status":
                print(governor.get_system_status())
                continue
            elif user_input.lower() == "/reset":
                governor.reset()
                print("Session reset.")
                continue

            response = governor.process(user_input)

            # Print moral reasoning summary
            if response.moral_justification.triggered_reasons:
                reasons = [r.reason_type.value for r in response.moral_justification.triggered_reasons]
                print(f"[Moral: {', '.join(reasons)}]")

            if response.chosen_mat:
                print(f"[Action: {response.chosen_mat.mat_type.value}]")

            status = "✓" if response.compliance_result.compliant else "✗"
            print(f"[Guard: {status}]")

            print(f"\nTHERAPAI: {response.response_text}\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
