"""Supervisor -> (Regulation/Case/Procedure) -> Synthesis 전체 파이프라인."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import config
from .agents import (
    AgentResult,
    CaseAgent,
    ProcedureAgent,
    RegulationAgent,
    SupervisorAgent,
    SynthesisAgent,
    SynthesisResult,
)
from .llm import OllamaLLM

_AGENT_CLASSES = {
    "regulation": RegulationAgent,
    "case": CaseAgent,
    "procedure": ProcedureAgent,
}


@dataclass
class PipelineTrace:
    query: str
    routed_agents: list[str]
    agent_results: list[AgentResult] = field(default_factory=list)
    synthesis: SynthesisResult | None = None


class DamageControlPipeline:
    """손상통제 대응 방안 추천을 위한 멀티 에이전트 RAG 파이프라인."""

    def __init__(self):
        llm = OllamaLLM()
        synthesis_llm = OllamaLLM(model=config.SYNTHESIS_MODEL)
        self.supervisor = SupervisorAgent(llm=llm)
        self.synthesis_agent = SynthesisAgent(llm=synthesis_llm)
        self._agent_cache = {}

    def _get_agent(self, domain: str):
        if domain not in self._agent_cache:
            self._agent_cache[domain] = _AGENT_CLASSES[domain]()
        return self._agent_cache[domain]

    def run(self, query: str) -> PipelineTrace:
        routed_agents = self.supervisor.route(query)

        with ThreadPoolExecutor(max_workers=max(len(routed_agents), 1)) as executor:
            futures = {
                domain: executor.submit(self._get_agent(domain).run, query)
                for domain in routed_agents
            }
            agent_results = [futures[domain].result() for domain in routed_agents]

        synthesis = self.synthesis_agent.synthesize(query, agent_results)

        return PipelineTrace(
            query=query,
            routed_agents=routed_agents,
            agent_results=agent_results,
            synthesis=synthesis,
        )
