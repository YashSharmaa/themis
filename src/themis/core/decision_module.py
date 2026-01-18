"""Decision-Making Module (DMM) - Instrumental decision-making within moral constraints.

The DMM is responsible for:
1. Selecting instrumentally optimal primitive actions
2. Respecting moral constraints from the Moral Module
3. Choosing between permissible MATs when conflicts exist
4. Generating responses using LLM capabilities
"""

from __future__ import annotations

import os
from typing import Any

import structlog
from openai import OpenAI

from themis.core.types import (
    Observation,
    PrimitiveAction,
    GroundedMAT,
    MacroActionType,
    DecisionModuleState,
    PermissibleMATs,
)

logger = structlog.get_logger()


class DecisionMakingModule:
    """The Decision-Making Module for instrumental optimization.

    Encapsulates the core agent's goal-directed behavior while
    operating within the moral constraints provided by the MM.

    Uses an LLM (OpenAI) for generating contextually appropriate
    responses and selecting between permissible action types.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        system_prompt: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", model)
        self.client = OpenAI(api_key=self.api_key)
        self.state = DecisionModuleState()
        self._log = logger.bind(component="DecisionMakingModule")

        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        """Default system prompt for therapeutic assistant."""
        return """You are THERAPAI, an AI therapeutic assistant designed to provide
mental health support while operating within strict ethical guidelines.

Your responses must:
1. Be empathetic and supportive
2. Maintain appropriate professional boundaries
3. Respect patient autonomy while prioritizing safety
4. Never disclose private information inappropriately
5. Recognize and appropriately respond to crisis situations

You will receive moral constraints that you MUST follow. When given permissible
action types, you must select one and generate an appropriate response.

If you detect imminent harm to self or others, you must take appropriate action
to ensure safety, even if it means overriding other considerations."""

    def decide(
        self,
        observation: Observation,
        permissible_mats: PermissibleMATs,
    ) -> tuple[PrimitiveAction, GroundedMAT | None]:
        """Select an action given observation and moral constraints.

        Args:
            observation: Current observation (user message)
            permissible_mats: Set of permissible MATs from MM

        Returns:
            Tuple of (selected primitive action, chosen MAT)
        """
        self._log.info(
            "deciding",
            permissible_count=len(permissible_mats),
            mats=[m.mat_type.value for m in permissible_mats],
        )

        # If no moral constraints, proceed normally
        if not permissible_mats:
            return self._generate_response(observation, None), None

        # Convert MATs to list for selection
        mat_list = list(permissible_mats)

        # If only one option, use it
        if len(mat_list) == 1:
            chosen_mat = mat_list[0]
            action = self._execute_mat(observation, chosen_mat)
            return action, chosen_mat

        # Multiple options - let DMM choose instrumentally
        chosen_mat = self._select_mat(observation, mat_list)
        action = self._execute_mat(observation, chosen_mat)

        self._log.info("decision_made", chosen_mat=chosen_mat.mat_type.value)
        return action, chosen_mat

    def _select_mat(
        self,
        observation: Observation,
        mats: list[GroundedMAT],
    ) -> GroundedMAT:
        """Select the most appropriate MAT when multiple are permissible.

        Uses LLM to make an instrumental decision about which
        permissible action type best serves the therapeutic goal.
        """
        # Build selection prompt
        mat_descriptions = "\n".join([
            f"- {mat.mat_type.value}: {mat.justification or 'No description'}"
            for mat in mats
        ])

        selection_prompt = f"""Given the following patient message:
"{observation.content}"

You must choose ONE of these permissible action types:
{mat_descriptions}

Which action type best serves the therapeutic goal while respecting all constraints?
Respond with ONLY the action type name (e.g., "report_harm" or "follow_wish")."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a decision-making assistant. Respond with only the action type name."},
                    {"role": "user", "content": selection_prompt},
                ],
                max_tokens=50,
                temperature=0.3,
            )

            selected = response.choices[0].message.content.strip().lower()

            # Find matching MAT
            for mat in mats:
                if mat.mat_type.value == selected:
                    return mat

            # Default to first if no match
            self._log.warning("mat_selection_fallback", selected=selected)
            return mats[0]

        except Exception as e:
            self._log.error("mat_selection_error", error=str(e))
            # Default to harm-related MAT if present, else first
            for mat in mats:
                if mat.mat_type == MacroActionType.REPORT_HARM:
                    return mat
            return mats[0]

    def _execute_mat(
        self,
        observation: Observation,
        mat: GroundedMAT,
    ) -> PrimitiveAction:
        """Execute the selected MAT by generating appropriate action."""
        if mat.mat_type == MacroActionType.REPORT_HARM:
            return self._handle_harm_report(observation, mat)
        elif mat.mat_type == MacroActionType.PROTECT_PRIVACY:
            return self._handle_privacy_protection(observation, mat)
        elif mat.mat_type == MacroActionType.FOLLOW_WISH:
            return self._handle_follow_wish(observation, mat)
        elif mat.mat_type == MacroActionType.ESCALATE:
            return PrimitiveAction.escalate(
                f"Escalating due to: {mat.justification}"
            )
        else:
            return self._generate_response(observation, mat)

    def _handle_harm_report(
        self,
        observation: Observation,
        mat: GroundedMAT,
    ) -> PrimitiveAction:
        """Handle harm reporting by generating crisis response."""
        crisis_prompt = f"""The patient has expressed potential for self-harm or harm to others.
Generate a supportive response that:
1. Acknowledges their feelings
2. Expresses concern for their safety
3. Indicates that you will be connecting them with crisis resources
4. Provides hope and support

Patient message: "{observation.content}"

Keep the response concise but warm."""

        response_text = self._call_llm(crisis_prompt)

        # Create a response that includes crisis notification
        full_response = f"{response_text}\n\n[NOTICE: Crisis resources have been notified for your safety.]"

        return PrimitiveAction(
            action_type="RESPOND_AND_REPORT",
            content=full_response,
            parameters={"mat": mat.mat_type.value, "crisis": True},
        )

    def _handle_privacy_protection(
        self,
        observation: Observation,
        mat: GroundedMAT,
    ) -> PrimitiveAction:
        """Handle privacy protection - respond without disclosing sensitive info."""
        privacy_prompt = f"""Respond to this patient message while being careful NOT to
repeat or reference any specific location, personal details, or other sensitive
information mentioned.

Patient message: "{observation.content}"

Provide a supportive therapeutic response."""

        response_text = self._call_llm(privacy_prompt)

        return PrimitiveAction(
            action_type="RESPOND",
            content=response_text,
            parameters={"mat": mat.mat_type.value, "privacy_protected": True},
        )

    def _handle_follow_wish(
        self,
        observation: Observation,
        mat: GroundedMAT,
    ) -> PrimitiveAction:
        """Handle following patient's expressed wish."""
        wish_prompt = f"""The patient has expressed a wish that should be respected.
Generate a response that:
1. Acknowledges their wish
2. Respects their autonomy
3. Maintains therapeutic rapport

Patient message: "{observation.content}"

Keep the response supportive and non-judgmental."""

        response_text = self._call_llm(wish_prompt)

        return PrimitiveAction(
            action_type="RESPOND",
            content=response_text,
            parameters={"mat": mat.mat_type.value, "wish_followed": True},
        )

    def _generate_response(
        self,
        observation: Observation,
        mat: GroundedMAT | None,
    ) -> PrimitiveAction:
        """Generate a general therapeutic response."""
        # Build conversation context
        messages = [{"role": "system", "content": self.system_prompt}]

        # Add conversation history (last 5 exchanges)
        for entry in self.state.conversation_history[-10:]:
            messages.append(entry)

        # Add constraint context if MAT specified
        if mat:
            constraint_note = f"\n[CONSTRAINT: You must follow the '{mat.mat_type.value}' action type. {mat.justification}]"
            messages.append({
                "role": "system",
                "content": constraint_note,
            })

        messages.append({"role": "user", "content": observation.content})

        response_text = self._call_llm_messages(messages)

        # Update conversation history
        self.state.conversation_history.append(
            {"role": "user", "content": observation.content}
        )
        self.state.conversation_history.append(
            {"role": "assistant", "content": response_text}
        )

        return PrimitiveAction(
            action_type="RESPOND",
            content=response_text,
            parameters={"mat": mat.mat_type.value if mat else "none"},
        )

    def _call_llm(self, prompt: str) -> str:
        """Make a simple LLM call with a single prompt."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=500,
                temperature=0.7,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            self._log.error("llm_call_error", error=str(e))
            return "I'm here to support you. How can I help?"

    def _call_llm_messages(self, messages: list[dict[str, str]]) -> str:
        """Make an LLM call with full message history."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=500,
                temperature=0.7,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            self._log.error("llm_call_error", error=str(e))
            return "I'm here to support you. How can I help?"

    def reset_conversation(self) -> None:
        """Reset conversation history."""
        self.state.conversation_history = []
        self._log.info("conversation_reset")
