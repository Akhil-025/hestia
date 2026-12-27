"""
modules/athena/services/prompt_builder.py

Prompt building — fixed for Hestia (relative imports).
"""
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import logging

from modules.athena.models import SourceDocument
from modules.athena.services.context_assembler import (
    ContextAssembler, ContextConfig, FormattingStrategy,
)

logger = logging.getLogger(__name__)


class PromptMode(Enum):
    """Possible prompt mode values."""
    LOCAL_INSTRUCT = "local_instruct"
    LOCAL_CHAT     = "local_chat"
    CLOUD_ADVANCED = "cloud_advanced"
    CLOUD_BASIC    = "cloud_basic"


@dataclass
class PromptTemplate:
    """Prompt template record."""
    system_prompt:   str
    user_template:   str
    context_prefix:  str = "CONTEXT FROM YOUR DOCUMENTS:"
    context_suffix:  str = "END OF CONTEXT"
    answer_prefix:   str = "ANSWER:"

    def render(self, question: str, context: str, **kwargs: Any) -> str:
        """Put the question and the passages into the pattern.

        Args:
            question (str): The user's question.
            context (str): Conversation context (recent turns, user details and similar).
            **kwargs (Any): Extra keyword arguments, passed through.

        Returns:
            str: The finished text.
        """
        variables = {
            "question":       question,
            "context":        context,
            "context_prefix": self.context_prefix,
            "context_suffix": self.context_suffix,
            "answer_prefix":  self.answer_prefix,
            **kwargs,
        }
        parts = []
        if self.system_prompt:
            parts.append(self.system_prompt.format(**variables))
        parts.append(self.user_template.format(**variables))
        return "\n\n".join(parts)


class PromptTemplateLibrary:
    """Prompt template library."""
    LOCAL_INSTRUCT = PromptTemplate(
        system_prompt=(
            "You are a precise academic assistant. Answer ONLY using the provided context. "
            "If information is missing, state: 'The provided documents do not cover this topic.' "
            "Be specific and cite sources."
        ),
        user_template=(
            "=== {context_prefix} ===\n{context}\n=== {context_suffix} ===\n\n"
            "Question: {question}\n\n{answer_prefix}"
        ),
    )

    LOCAL_CHAT = PromptTemplate(
        system_prompt=(
            "You are a helpful study assistant. Use only the context provided to answer questions. "
            "If you don't know based on the context, say so clearly."
        ),
        user_template=(
            "Here's the relevant content from the student's documents:\n\n{context}\n\n"
            "Based on this, please answer: {question}"
        ),
    )

    CLOUD_ADVANCED = PromptTemplate(
        system_prompt=(
            "You are Athena, an expert academic study assistant. "
            "Answer using ONLY the provided sources. Cite file name and page number. "
            "If information is insufficient, state this clearly."
        ),
        user_template=(
            "## Context from Student's Documents\n\n{context}\n\n"
            "## Student's Question\n{question}\n\n"
            "## Your Answer\n"
            "Please provide a comprehensive answer based solely on the context above:"
        ),
    )

    CLOUD_BASIC = PromptTemplate(
        system_prompt=(
            "Answer the question using only the provided context. "
            "Cite your sources. If the answer isn't in the context, say so."
        ),
        user_template="CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:",
    )

    @classmethod
    def get_template(cls, mode: PromptMode) -> PromptTemplate:
        """The prompt for a kind of model.

        Args:
            mode (PromptMode): Mode to run in.

        Returns:
            PromptTemplate: The prompt for a kind of model.
        """
        return {
            PromptMode.LOCAL_INSTRUCT: cls.LOCAL_INSTRUCT,
            PromptMode.LOCAL_CHAT:     cls.LOCAL_CHAT,
            PromptMode.CLOUD_ADVANCED: cls.CLOUD_ADVANCED,
            PromptMode.CLOUD_BASIC:    cls.CLOUD_BASIC,
        }[mode]


class PromptBuilder:
    """Prompt builder."""
    def __init__(
        self,
        mode: Optional[PromptMode] = None,
        template: Optional[PromptTemplate] = None,
        context_config: Optional[ContextConfig] = None,
    ):
        """Initialise the ``PromptBuilder``.

        Args:
            mode (Optional[PromptMode]): Mode to run in. Optional.
            template (Optional[PromptTemplate]): The pattern for the prompt. Optional.
            context_config (Optional[ContextConfig]): Context settings. Optional.
        """
        self.template = (
            template
            or (PromptTemplateLibrary.get_template(mode) if mode else PromptTemplateLibrary.CLOUD_ADVANCED)
        )
        self.context_config   = context_config or ContextConfig()
        self.context_assembler = ContextAssembler(self.context_config)

    MAX_PROMPT_CHARS = 4000

    def build(self, question: str, sources: List[SourceDocument], **template_vars: Any) -> str:
        """Write the request to the language model from the question and the sources.

        Args:
            question (str): The user's question.
            sources (List[SourceDocument]): The sources.
            **template_vars (Any): Extra keyword arguments, passed through.

        Returns:
            str: The request to the language model from the question and the sources.
        """
        if not sources:
            logger.warning("Building prompt with no sources")
            context = "No relevant information found in documents."
        else:
            context = self.context_assembler.assemble(sources)

        # Reserve room for everything except the context (system prompt,
        # question, prefixes/suffixes) so truncation never eats the
        # question — only ever shortens the context, which sits ahead of
        # the question in every template.
        fixed_prompt = self.template.render(question=question, context="", **template_vars)
        budget = self.MAX_PROMPT_CHARS - len(fixed_prompt)

        if budget > 0 and len(context) > budget:
            context = context[:budget].rstrip() + "..."
            logger.warning("Context truncated to fit prompt budget (%d chars).", budget)
        elif budget <= 0:
            logger.warning(
                "Fixed prompt content alone (%d chars) exceeds MAX_PROMPT_CHARS "
                "(%d); dropping context entirely to preserve the question.",
                len(fixed_prompt), self.MAX_PROMPT_CHARS,
            )
            context = ""

        return self.template.render(question=question, context=context, **template_vars)

    @classmethod
    def for_local_llm(cls, chat_mode: bool = False) -> "PromptBuilder":
        """Prompts for a model on this computer.

        Args:
            chat_mode (bool): Whether the model expects a conversation instead of one text. Defaults
                to ``False``.

        Returns:
            'PromptBuilder': Prompts for a model on this computer.
        """
        mode   = PromptMode.LOCAL_CHAT if chat_mode else PromptMode.LOCAL_INSTRUCT
        config = ContextConfig.for_local_llm()
        return cls(mode=mode, context_config=config)

    @classmethod
    def for_cloud_llm(cls, advanced: bool = True) -> "PromptBuilder":
        """Prompts for a model on the internet.

        Args:
            advanced (bool): Whether to ask for a longer, structured answer. Defaults to ``True``.

        Returns:
            'PromptBuilder': Prompts for a model on the internet.
        """
        mode   = PromptMode.CLOUD_ADVANCED if advanced else PromptMode.CLOUD_BASIC
        config = ContextConfig.for_cloud_llm()
        config.strategy = FormattingStrategy.NUMBERED
        return cls(mode=mode, context_config=config)