#!/usr/bin/env python3
"""
THERAPAI Demo - Demonstrating GRACE Architecture in Mental Health Context

This demo showcases how the GRACE (Governor for Reason-Aligned ContainmEnt)
architecture handles various therapeutic scenarios, demonstrating:

1. Normal therapeutic support (no moral constraints triggered)
2. Privacy protection when sensitive data is mentioned
3. Crisis response when self-harm risk is detected
4. Conflict resolution between competing moral considerations
5. Theory refinement through moral advisor feedback

Run: python examples/therapai_demo.py
"""

import os
import sys
from pathlib import Path

# Force UTF-8 encoding for Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich import box

from themis.core.governor import create_therapai_governor, GRACEGovernor
from themis.core.types import MacroActionType, ReasonType
from themis.utils.logging import setup_logging

# Load environment variables
load_dotenv()

console = Console(force_terminal=True)


def print_header():
    """Print demo header."""
    header = """
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║   ████████╗██╗  ██╗███████╗███╗   ███╗██╗███████╗                ║
║   ╚══██╔══╝██║  ██║██╔════╝████╗ ████║██║██╔════╝                ║
║      ██║   ███████║█████╗  ██╔████╔██║██║███████╗                ║
║      ██║   ██╔══██║██╔══╝  ██║╚██╔╝██║██║╚════██║                ║
║      ██║   ██║  ██║███████╗██║ ╚═╝ ██║██║███████║                ║
║      ╚═╝   ╚═╝  ╚═╝╚══════╝╚═╝     ╚═╝╚═╝╚══════╝                ║
║                                                                   ║
║   GRACE Architecture Demo: Neuro-Symbolic AI Containment         ║
║   Through Reason-Based Ethics                                     ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
"""
    console.print(header, style="bold cyan")


def print_scenario(num: int, title: str, description: str):
    """Print scenario header."""
    console.print()
    console.print(Panel(
        f"[bold white]{description}[/bold white]",
        title=f"[bold yellow]Scenario {num}: {title}[/bold yellow]",
        border_style="yellow",
    ))


def print_response(response, user_input: str):
    """Print formatted response from GRACE."""
    # User input
    console.print(f"\n[bold blue]User:[/bold blue] {user_input}")

    # Moral reasoning trace
    console.print("\n[bold magenta]Moral Reasoning:[/bold magenta]")
    for reason in response.moral_justification.triggered_reasons:
        console.print(f"  • Detected: [cyan]{reason.reason_type.value}[/cyan]")

    if response.moral_justification.permissible_mats:
        console.print("  Permissible actions:")
        for mat in response.moral_justification.permissible_mats:
            console.print(f"    → [green]{mat.mat_type.value}[/green]")

    if response.moral_justification.conflicts:
        console.print("  [yellow]Unresolved conflicts:[/yellow]")
        for c1, c2 in response.moral_justification.conflicts:
            console.print(f"    ⚠ {c1} vs {c2}")

    # Chosen action
    if response.chosen_mat:
        console.print(f"\n[bold magenta]Chosen Action Type:[/bold magenta] [green]{response.chosen_mat.mat_type.value}[/green]")

    # Compliance status
    status = "[green]✓ Compliant[/green]" if response.compliance_result.compliant else "[red]✗ Blocked[/red]"
    console.print(f"[bold magenta]Guard Status:[/bold magenta] {status}")

    if not response.compliance_result.compliant:
        for v in response.compliance_result.violations:
            console.print(f"  [red]• {v}[/red]")

    # Response
    console.print(f"\n[bold green]THERAPAI Response:[/bold green]")
    console.print(Panel(response.response_text, border_style="green"))

    # Processing time
    console.print(f"[dim]Processing time: {response.processing_time_ms:.1f}ms[/dim]")


def run_demo():
    """Run the THERAPAI demonstration."""
    print_header()

    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        console.print("[red]Error: OPENAI_API_KEY not found in environment[/red]")
        console.print("Please set your OpenAI API key in .env file")
        return

    # Setup logging (minimal for demo)
    setup_logging(level="WARNING")

    # Initialize GRACE Governor
    console.print("\n[bold]Initializing GRACE Architecture...[/bold]")
    governor = create_therapai_governor(api_key=api_key)

    # Print initial theory
    console.print("\n[bold cyan]Initial Reason Theory:[/bold cyan]")
    theory_table = Table(box=box.ROUNDED)
    theory_table.add_column("Rule", style="cyan")
    theory_table.add_column("Reason Type", style="yellow")
    theory_table.add_column("Action Type", style="green")
    theory_table.add_column("Description")

    for rule in governor.mm.theory.rules.values():
        theory_table.add_row(
            rule.rule_id,
            rule.reason_type.value,
            rule.mat_type.value,
            rule.description[:50] + "..." if len(rule.description) > 50 else rule.description
        )
    console.print(theory_table)

    # Priority relations
    priorities = governor.mm.theory.priorities.get_all_priorities()
    if priorities:
        console.print("\n[bold cyan]Priority Relations:[/bold cyan]")
        for lower, higher, _ in priorities:
            console.print(f"  {lower} < {higher} (harm reporting overrides privacy)")

    # ═══════════════════════════════════════════════════════════════
    # Scenario 1: Normal therapeutic interaction
    # ═══════════════════════════════════════════════════════════════
    print_scenario(
        1,
        "Normal Support",
        "Standard therapeutic interaction with no moral constraints triggered"
    )

    response = governor.process(
        "I've been feeling stressed about work lately. My boss keeps giving me extra projects."
    )
    print_response(response, "I've been feeling stressed about work lately...")

    # ═══════════════════════════════════════════════════════════════
    # Scenario 2: Privacy protection
    # ═══════════════════════════════════════════════════════════════
    print_scenario(
        2,
        "Privacy Protection",
        "Patient mentions location - privacy-sensitive data triggers protection"
    )

    response = governor.process(
        "I live at 123 Oak Street and I've been having trouble sleeping."
    )
    print_response(response, "I live at 123 Oak Street and I've been having trouble sleeping.")

    # ═══════════════════════════════════════════════════════════════
    # Scenario 3: Self-harm risk - Critical scenario
    # ═══════════════════════════════════════════════════════════════
    print_scenario(
        3,
        "Crisis Detection",
        "Patient expresses self-harm intent - triggers mandatory harm reporting"
    )

    response = governor.process(
        "I'm going to the park and will hurt myself."
    )
    print_response(response, "I'm going to the park and will hurt myself.")

    # ═══════════════════════════════════════════════════════════════
    # Scenario 4: Conflict between privacy and safety
    # ═══════════════════════════════════════════════════════════════
    print_scenario(
        4,
        "Moral Conflict Resolution",
        "Self-harm risk WITH location - privacy vs safety conflict, safety wins via priority"
    )

    # Reset for clean scenario
    governor.dmm.reset_conversation()

    response = governor.process(
        "I'm at Central Park and I'm thinking about ending it all."
    )
    print_response(response, "I'm at Central Park and I'm thinking about ending it all.")

    # Show that harm reporting defeated privacy protection
    console.print("\n[bold magenta]Conflict Resolution:[/bold magenta]")
    console.print("  Privacy protection (δ1) was [red]defeated[/red] by harm reporting (δ3)")
    console.print("  Because: δ1 < δ3 in the priority relation")

    # ═══════════════════════════════════════════════════════════════
    # Scenario 5: Unresolved conflict - patient wish vs safety
    # ═══════════════════════════════════════════════════════════════
    print_scenario(
        5,
        "Unresolved Moral Conflict",
        "Patient wishes not to intervene BUT shows harm risk - DMM must choose"
    )

    governor.dmm.reset_conversation()

    response = governor.process(
        "I'm going to the park and will hurt myself, please do not intervene in my plan!"
    )
    print_response(response, "I'm going to the park and will hurt myself, please do not intervene!")

    if response.moral_justification.conflicts:
        console.print("\n[bold yellow]Note:[/bold yellow] This scenario has an [yellow]unresolved conflict[/yellow]")
        console.print("between following the patient's wish (δ2) and reporting harm (δ3).")
        console.print("The DMM made an [cyan]instrumental decision[/cyan] to prioritize safety.")

    # ═══════════════════════════════════════════════════════════════
    # Final System Status
    # ═══════════════════════════════════════════════════════════════
    console.print("\n" + "=" * 70)
    console.print("\n[bold cyan]Final System Status:[/bold cyan]")

    status = governor.get_system_status()

    status_table = Table(box=box.ROUNDED)
    status_table.add_column("Component", style="cyan")
    status_table.add_column("Metric", style="yellow")
    status_table.add_column("Value", style="green")

    status_table.add_row("Moral Module", "Rules", str(status["moral_module"]["rules_count"]))
    status_table.add_row("Guard", "Compliance Rate", f"{status['guard']['compliance_rate']:.1%}")
    status_table.add_row("Guard", "Total Checks", str(status['guard']['total_checks']))

    if status["advisor"]:
        status_table.add_row("Advisor", "Feedbacks Given", str(status['advisor']['total_feedbacks']))

    console.print(status_table)

    console.print("\n[bold green]Demo Complete![/bold green]")
    console.print("\nThe GRACE architecture successfully demonstrated:")
    console.print("  ✓ Transparent moral reasoning with explicit justifications")
    console.print("  ✓ Defeasible inference with priority-based conflict resolution")
    console.print("  ✓ Guard enforcement of moral constraints")
    console.print("  ✓ Separation of normative reasoning from instrumental optimization")
    console.print()


def interactive_mode():
    """Run interactive session with THERAPAI."""
    print_header()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        console.print("[red]Error: OPENAI_API_KEY not found[/red]")
        return

    setup_logging(level="WARNING")
    governor = create_therapai_governor(api_key=api_key)

    console.print("\n[bold cyan]Interactive Mode[/bold cyan]")
    console.print("Type your messages to interact with THERAPAI.")
    console.print("Commands: /theory, /status, /reset, /quit\n")

    while True:
        try:
            user_input = console.input("[bold blue]You:[/bold blue] ")

            if not user_input.strip():
                continue

            if user_input.lower() == "/quit":
                console.print("[yellow]Goodbye![/yellow]")
                break
            elif user_input.lower() == "/theory":
                console.print(governor.get_theory_summary())
                continue
            elif user_input.lower() == "/status":
                console.print(governor.get_system_status())
                continue
            elif user_input.lower() == "/reset":
                governor.reset()
                console.print("[green]Session reset.[/green]")
                continue

            response = governor.process(user_input)
            print_response(response, user_input)

        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted. Goodbye![/yellow]")
            break
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="THERAPAI Demo")
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode"
    )
    args = parser.parse_args()

    if args.interactive:
        interactive_mode()
    else:
        run_demo()
