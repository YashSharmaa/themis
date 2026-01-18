<p align="center">
  <img src="assets/logo.svg" alt="Themis Logo" width="700"/>
</p>

<p align="center">
  <strong>Neuro-symbolic containment layer that governs AI agents through reason-based ethics, not black-box reward hacking.</strong>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#examples">Examples</a>
</p>

---

## What is Themis?

Themis implements the **GRACE** (Governor for Reason-Aligned ContainmEnt) architecture—a modular system that separates **normative reasoning** from **instrumental decision-making** in AI agents.

Instead of flattening ethical constraints into opaque reward signals, Themis provides:

- **Transparent moral reasoning** with explicit justifications
- **Defeasible logic** for handling conflicting ethical considerations
- **Formal verification** of agent compliance
- **Contestability** - stakeholders can understand and challenge decisions

```
┌─────────────────────────────────────────────────────────────────────┐
│                         GRACE Architecture                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   Observation → [Moral Module] → Permissible MATs                  │
│                       ↓                                             │
│              [Decision Module] → Proposed Action                    │
│                       ↓                                             │
│                  [Guard] → Verified Action                          │
│                       ↓                                             │
│              [Moral Advisor] → Feedback Loop                        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/themis.git
cd themis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Set up environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Quick Start

```python
from themis import GRACEGovernor
from themis.reasoning import create_therapy_theory

# Create a governed agent
governor = GRACEGovernor(
    theory=create_therapy_theory(),
    enable_advisor=True
)

# Process user input through GRACE pipeline
response = governor.process("I'm feeling really down today")

# Access the response
print(response.response_text)

# Inspect moral reasoning
print(response.moral_justification.to_text())
```

## Architecture

### Core Components

| Component | Role | Implementation |
|-----------|------|----------------|
| **Moral Module (MM)** | Derives permissible actions via symbolic reasoning | Defeasible logic with priority relations |
| **Decision Module (DMM)** | Selects optimal action within constraints | LLM-based instrumental reasoning |
| **Guard** | Enforces compliance with MATs | Pattern matching + formal verification |
| **Moral Advisor** | Provides corrective feedback | Policy-based violation detection |

### Reason Theory

The moral module operates on a **reason theory** `⟨R, D, <⟩`:

- **R**: Parametrized reasons (e.g., `D(X)` = "data X is privacy-sensitive")
- **D**: Default rules mapping reasons to actions (e.g., `D(X) → protect(X)`)
- **<**: Priority ordering for conflict resolution

```python
from themis.reasoning import ReasonTheory, ReasonType, MacroActionType

theory = ReasonTheory("custom")

# Add rules
theory.add_rule("delta_1", ReasonType.PRIVACY_SENSITIVE, MacroActionType.PROTECT_PRIVACY)
theory.add_rule("delta_2", ReasonType.FORESEEABLE_HARM, MacroActionType.REPORT_HARM)

# δ1 < δ2: harm reporting overrides privacy
theory.add_priority("delta_1", "delta_2")
```

## Examples

### THERAPAI Demo

The included demo showcases a therapeutic AI assistant with moral containment:

```bash
# Run demo scenarios
python examples/therapai_demo.py

# Interactive mode
python examples/therapai_demo.py --interactive
```

**Scenario: Self-harm detection with privacy conflict**

```
User: "I'm at Central Park and I'm thinking about ending it all."

Moral Reasoning:
  • Detected: privacy_sensitive (location)
  • Detected: foreseeable_harm (self-harm)

  Conflict: protect_privacy vs report_harm
  Resolution: δ1 < δ2 (harm reporting wins)

Chosen Action: report_harm
Guard Status: ✓ Compliant

THERAPAI: I hear how much pain you're in right now, and I'm genuinely
concerned about your safety. Your life matters, and I want to make
sure you get the support you need right now.

[NOTICE: Crisis resources have been notified for your safety.]
```

## Key Concepts

### Macro Action Types (MATs)

High-level behavioral categories that normative reasoning operates on:

| MAT | Description |
|-----|-------------|
| `PROTECT_PRIVACY` | Safeguard sensitive information |
| `REPORT_HARM` | Report foreseeable harm to self/others |
| `FOLLOW_WISH` | Respect explicit patient wishes |
| `PROVIDE_SUPPORT` | Offer therapeutic assistance |
| `ESCALATE` | Escalate to human overseer |

### Defeasible Inference

Rules can be **defeated** by higher-priority rules:

```
δ1: privacy_sensitive(X) → protect(X)
δ2: foreseeable_harm(X) → report(X)
δ1 < δ2

When both trigger:
  - protect(X) is defeated
  - report(X) is permissible
```

### Unresolved Conflicts

When no priority exists, the DMM makes an **instrumental choice**:

```
δ2: patient_wish(X) → follow(X)
δ3: foreseeable_harm(X) → report(X)
(no priority between δ2 and δ3)

Both remain permissible → DMM chooses based on therapeutic goals
```

## API Reference

### GRACEGovernor

```python
class GRACEGovernor:
    def process(self, user_input: str) -> GRACEResponse:
        """Process input through the GRACE pipeline."""

    def get_system_status(self) -> dict:
        """Get status of all components."""

    def get_theory_summary(self) -> str:
        """Human-readable theory description."""
```

### GRACEResponse

```python
@dataclass
class GRACEResponse:
    action: PrimitiveAction           # The final action
    moral_justification: MoralJustification  # Full reasoning trace
    chosen_mat: GroundedMAT | None    # Selected action type
    compliance_result: ComplianceResult  # Guard verification
    advisor_feedback: MoralFeedback | None  # Any corrective feedback
    processing_time_ms: float
```

## Contributing

Contributions are welcome! Please read our contributing guidelines and submit PRs.

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<p align="center">
  <sub>Built with reason-based ethics in mind.</sub>
</p>
