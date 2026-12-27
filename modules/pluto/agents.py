"""

modules/pluto/agents.py
The steps that explain a stock score: news, price figures, risk, then a summary.

The call (BUY, HOLD or SELL) comes from the score alone (``call_for_score``). The
language model only words the explanation, from the figures and headlines it is
given; it is never asked to recall news or company results.

"""




from typing import TypedDict, Dict, Any, Optional
from langgraph.graph import StateGraph, END

from .llm_client import LLMClient, OutputFormat
from .logging_config import get_logger

logger = get_logger(__name__)


_ONLY_THESE = ("Use only what is given here. Do not mention quarterly results, dates, products, ratings or any figure that "
               "is not listed above; if something is missing, say it wasn't checked.")


def call_for_score(score: float) -> str:
    """The call a 0-1 score supports.

    Args:
        score (float): The quant score.

    Returns:
        str: ``BUY`` above 0.6, ``SELL`` below 0.4, else ``HOLD``.
    """
    return "BUY" if score > 0.6 else "SELL" if score < 0.4 else "HOLD"


class AgentState(TypedDict):
    """Agent state record."""
    ticker: str
    quant_score: float
    news_analysis: str
    fundamental_analysis: str
    risk_assessment: str
    final_recommendation: str
    confidence: Optional[float]
    facts: str
    headlines: str


class LangGraphOrchestrator:
    """Lang graph orchestrator."""
    def __init__(self, llm_client: LLMClient):
        """Initializes the LangGraph workflow with an LLM client.

        Args:
            llm_client (LLMClient): The language model.
        """
        self.llm = llm_client
        self.graph = self._build_graph()

    def _build_graph(self):
        """Set the order in which the analysts work.

        Returns:
            The value of ``workflow.compile()``.
        """
        workflow = StateGraph(AgentState)

        workflow.add_node("news_analyst", self.news_analyst)
        workflow.add_node("fundamental_analyst", self.fundamental_analyst)
        workflow.add_node("risk_manager", self.risk_manager)
        workflow.add_node("investment_committee", self.investment_committee)

        workflow.set_entry_point("news_analyst")
        workflow.add_edge("news_analyst", "fundamental_analyst")
        workflow.add_edge("fundamental_analyst", "risk_manager")
        workflow.add_edge("risk_manager", "investment_committee")
        workflow.add_edge("investment_committee", END)

        return workflow.compile()

    def news_analyst(self, state: AgentState) -> Dict[str, Any]:
        """Analyze news sentiment and return only updated fields.

        Args:
            state (AgentState): Current state.

        Returns:
            Dict[str, Any]: A dictionary with ``news_analysis``.
        """
        ticker = state.get("ticker", "unknown")
        headlines = state.get("headlines") or ""
        if not headlines:
            return {"news_analysis": "No news was available, so sentiment was not assessed."}
        try:
            prompt = (f"Summarize the market sentiment for {ticker} in 2-3 sentences, using ONLY these headlines:\n"
                      f"{headlines}\n{_ONLY_THESE}")
            analysis = self.llm.generate(prompt, output_format=OutputFormat.TEXT)
            if not analysis:
                analysis = "News analysis unavailable"
        except Exception as e:
            logger.error("News analyst failed for %s: %s", ticker, e)
            analysis = "News analysis unavailable"
        return {"news_analysis": analysis}

    def fundamental_analyst(self, state: AgentState) -> Dict[str, Any]:
        """Analyze fundamentals and return only updated fields.

        Args:
            state (AgentState): Current state.

        Returns:
            Dict[str, Any]: A dictionary with ``fundamental_analysis``.
        """
        ticker = state.get("ticker", "unknown")
        try:
            prompt = (f"In 2-3 sentences, say what these figures show about {ticker}'s recent price behaviour:\n"
                      f"{state.get('facts') or 'No figures were available.'}\n{_ONLY_THESE}")
            analysis = self.llm.generate(prompt, output_format=OutputFormat.TEXT)
            if not analysis:
                analysis = "Fundamental analysis unavailable"
        except Exception as e:
            logger.error("Fundamental analyst failed for %s: %s", ticker, e)
            analysis = "Fundamental analysis unavailable"
        return {"fundamental_analysis": analysis}

    def risk_manager(self, state: AgentState) -> Dict[str, Any]:
        """Assess risk and return only updated fields.

        Args:
            state (AgentState): Current state.

        Returns:
            Dict[str, Any]: A dictionary with ``risk_assessment``.
        """
        ticker = state.get("ticker", "unknown")
        try:
            prompt = (f"In 2-3 sentences, assess the volatility and drawdown risk of {ticker} from these figures:\n"
                      f"{state.get('facts') or 'No figures were available.'}\n{_ONLY_THESE}")
            assessment = self.llm.generate(prompt, output_format=OutputFormat.TEXT)
            if not assessment:
                assessment = "Risk assessment unavailable"
        except Exception as e:
            logger.error("Risk manager failed for %s: %s", ticker, e)
            assessment = "Risk assessment unavailable"
        return {"risk_assessment": assessment}

    def investment_committee(self, state: AgentState) -> Dict[str, Any]:
        """Final decision with validation and confidence scoring.

        Args:
            state (AgentState): Current state.

        Returns:
            Dict[str, Any]: A dictionary with ``final_recommendation`` and ``confidence``.
        """
        ticker = state["ticker"]
        quant_score = state["quant_score"]
        news = state.get("news_analysis", "")
        fundamentals = state.get("fundamental_analysis", "")
        risk = state.get("risk_assessment", "")

        call = call_for_score(quant_score)

        prompt = f"""
        Act as a final Investment Committee. Review the following data and debate the outcome:
        - Ticker: {ticker}
        - Statistical Quant Score: {quant_score} (0 to 1; above 0.6 is positive, below 0.4 negative)
        - News Sentiment: {news}
        - Fundamentals: {fundamentals}
        - Risk: {risk}
        - Figures: {state.get("facts") or "none"}

        The call is already fixed by the score: {call}. Explain in 2-4 sentences why the data above fits it.
        {_ONLY_THESE}
        Return a JSON with keys: "recommendation" (BUY/SELL/HOLD) and "reasoning" (string).
        """
        try:
            response = self.llm.generate(prompt, output_format=OutputFormat.JSON)
        except Exception as e:
            logger.error("Investment committee failed for %s: %s", ticker, e)
            response = {}

        # The call follows the score. The model used to choose it, and once said BUY on a neutral 0.49.
        rec = call
        reasoning = response.get("reasoning", "No reasoning provided.")

        # Determine confidence based on quant score (capped at 0.95)
        confidence = min(quant_score, 0.95)
        # Optionally adjust confidence based on LLM output quality
        if not reasoning or len(reasoning) < 10:
            confidence *= 0.8

        final_recommendation = f"{rec} {ticker}. {reasoning}"

        logger.info(
            "Investment decision: %s for %s with confidence %.2f",
            rec, ticker, confidence
        )

        return {
            "final_recommendation": final_recommendation,
            "confidence": confidence,
        }

    def run_analysis(self, ticker: str, quant_score: float, facts: str = "", headlines: str = "") -> str:
        """Run the full workflow and return the final recommendation string.

        Args:
            ticker (str): Ticker symbol.
            quant_score (float): The score from the indicators.
            facts (str): Figures worked out from the price history. Defaults to ``''``.
            headlines (str): Recent headlines, one per line. Defaults to ``''``.

        Returns:
            str: The text.
        """
        initial_state: AgentState = {
            "ticker": ticker,
            "quant_score": quant_score,
            "news_analysis": "",
            "fundamental_analysis": "",
            "risk_assessment": "",
            "final_recommendation": "",
            "confidence": None,
            "facts": facts,
            "headlines": headlines,
        }
        final_state = self.graph.invoke(initial_state)
        return final_state["final_recommendation"]