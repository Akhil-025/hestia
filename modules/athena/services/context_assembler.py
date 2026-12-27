"""
modules/athena/services/context_assembler.py

Context assembly — fixed for Hestia (relative imports).
"""
from typing import List, Optional
from dataclasses import dataclass
from enum import Enum
import logging

from modules.athena.models import SourceDocument, SearchResults

logger = logging.getLogger(__name__)


class FormattingStrategy(Enum):
    """Possible formatting strategy values."""
    DETAILED = "detailed"
    COMPACT  = "compact"
    PLAIN    = "plain"
    NUMBERED = "numbered"


@dataclass
class ContextConfig:
    """Context config record."""
    max_sources: int             = 5
    max_chars_per_source: int    = 2000
    include_headers: bool        = True
    strategy: FormattingStrategy = FormattingStrategy.DETAILED
    separator: str               = "\n\n"
    truncation_suffix: str       = "..."

    @classmethod
    def for_local_llm(cls) -> "ContextConfig":
        """Settings for a model on this computer: few, short sources.

        Returns:
            'ContextConfig': Settings for a model on this computer: few, short sources.
        """
        return cls(
            max_sources=3,
            max_chars_per_source=800,
            strategy=FormattingStrategy.COMPACT
        )

    @classmethod
    def for_cloud_llm(cls) -> "ContextConfig":
        """Settings for a model on the internet: longer, numbered sources.

        Returns:
            'ContextConfig': Settings for a model on the internet: longer, numbered sources.
        """
        return cls(max_sources=3, max_chars_per_source=2000, strategy=FormattingStrategy.NUMBERED)


class DetailedFormatter:
    """Detailed formatter."""
    @staticmethod
    def format_source(source: SourceDocument, index: int) -> str:
        """Write a passage with everything about its source.

        Args:
            source (SourceDocument): Where the data came from.
            index (int): Its number in the list.

        Returns:
            str: The formatted source.
        """
        subject_module = (
            f"{source.subject} → {source.module}" if source.subject and source.module
            else source.subject or "General"
        )
        header = (
            f"--- Excerpt {index}: {source.file_name} | {subject_module} "
            f"(Page {source.page_number}"
            f"{f', Chunk {source.chunk_number}' if source.chunk_number else ''}"
            f"{f', Relevance: {source.score:.2f}' if source.score else ''}) ---"
        )
        return f"{header}\n{source.text}"


class CompactFormatter:
    """Compact formatter."""
    @staticmethod
    def format_source(source: SourceDocument, index: int) -> str:
        """Write a passage with number, file and page.

        Args:
            source (SourceDocument): Where the data came from.
            index (int): Its number in the list.

        Returns:
            str: The formatted source.
        """
        return f"[{index}] {source.file_name} (p.{source.page_number})\n{source.text}"


class PlainFormatter:
    """Plain formatter."""
    @staticmethod
    def format_source(source: SourceDocument, index: int) -> str:
        """Write a passage without its source.

        Args:
            source (SourceDocument): Where the data came from.
            index (int): Its number in the list.

        Returns:
            str: The formatted source.
        """
        return source.text


class NumberedFormatter:
    """Numbered formatter."""
    @staticmethod
    def format_source(source: SourceDocument, index: int) -> str:
        """Write a passage with its source in one line.

        Args:
            source (SourceDocument): Where the data came from.
            index (int): Its number in the list.

        Returns:
            str: The formatted source.
        """
        citation = f"[Source {index}: {source.file_name}, Page {source.page_number}]"
        return f"{citation}\n{source.text}"


class ContextAssembler:
    """Context assembler."""
    _FORMATTERS = {
        FormattingStrategy.DETAILED: DetailedFormatter(),
        FormattingStrategy.COMPACT:  CompactFormatter(),
        FormattingStrategy.PLAIN:    PlainFormatter(),
        FormattingStrategy.NUMBERED: NumberedFormatter(),
    }

    def __init__(self, config: Optional[ContextConfig] = None):
        """Initialise the ``ContextAssembler``.

        Args:
            config (Optional[ContextConfig]): Configuration mapping. Optional.
        """
        self.config     = config or ContextConfig()
        self._formatter = self._FORMATTERS[self.config.strategy]

    def assemble(
        self,
        sources: List[SourceDocument],
        max_sources: Optional[int] = None,
        max_chars_per_source: Optional[int] = None,
    ) -> str:
        """Write sources as the text that a language model gets, within the limits.

        Args:
            sources (List[SourceDocument]): The sources.
            max_sources (Optional[int]): Maximum sources. Optional.
            max_chars_per_source (Optional[int]): Maximum chars per source. Optional.

        Returns:
            str: The finished text.
        """
        if not sources:
            return "No relevant context available."

        max_sources = max_sources or self.config.max_sources
        max_chars   = max_chars_per_source or self.config.max_chars_per_source

        limited   = sources[:max_sources]
        truncated = self._truncate_sources(limited, max_chars)

        formatted_parts = []
        for i, source in enumerate(truncated, start=1):
            try:
                formatted_parts.append(self._formatter.format_source(source, i))
            except Exception as e:
                logger.error(f"Failed to format source {i}: {e}", exc_info=True)
                formatted_parts.append(f"[Source {i}: Error formatting - {source.file_name}]")

        return self.config.separator.join(formatted_parts)

    def _truncate_sources(self, sources: List[SourceDocument], max_chars: int) -> List[SourceDocument]:
        """Shorten the sources that are too long.

        Args:
            sources (List[SourceDocument]): The sources.
            max_chars (int): How many characters at most.

        Returns:
            List[SourceDocument]: The entries, each a ``SourceDocument``.
        """
        truncated = []
        for source in sources:
            if len(source.text) <= max_chars:
                truncated.append(source)
            else:
                truncated_text = self._smart_truncate(source.text, max_chars)
                truncated.append(SourceDocument(
                    text=truncated_text,
                    file_name=source.file_name,
                    file_path=source.file_path,
                    page_number=source.page_number,
                    subject=source.subject,
                    module=source.module,
                    chunk_number=source.chunk_number,
                    score=source.score,
                ))
        return truncated

    def _smart_truncate(self, text: str, max_chars: int) -> str:
        """Cut a text at the end of a sentence near the limit.

        Args:
            text (str): The text to work on.
            max_chars (int): How many characters at most.

        Returns:
            str: The finished text.
        """
        if len(text) <= max_chars:
            return text
        truncate_point = max_chars - len(self.config.truncation_suffix)
        last_sentence = max(
            text.rfind(". ", 0, truncate_point),
            text.rfind("! ", 0, truncate_point),
            text.rfind("? ", 0, truncate_point),
        )
        if last_sentence > max_chars * 0.7:
            return text[:last_sentence + 1].rstrip() + self.config.truncation_suffix
        last_space = text.rfind(" ", 0, truncate_point)
        if last_space > 0:
            return text[:last_space].rstrip() + self.config.truncation_suffix
        return text[:truncate_point].rstrip() + self.config.truncation_suffix

    @classmethod
    def from_search_results(cls, search_results: SearchResults, config: Optional[ContextConfig] = None) -> str:
        """Build an instance from search results.

        Args:
            search_results (SearchResults): What the search found.
            config (Optional[ContextConfig]): Configuration mapping. Optional.

        Returns:
            str: An instance from search results.
        """
        assembler = cls(config)
        return assembler.assemble(search_results.to_source_documents())


# Backward compat
def assemble_context(sources: List[SourceDocument], include_headers: bool = True) -> str:
    """Write sources as the text that a language model gets.

    Args:
        sources (List[SourceDocument]): The sources.
        include_headers (bool): Whether each passage gets a line with its source. Defaults to
            ``True``.

    Returns:
        str: The finished text.
    """
    config = ContextConfig(
        strategy=FormattingStrategy.DETAILED if include_headers else FormattingStrategy.PLAIN
    )
    return ContextAssembler(config).assemble(sources)