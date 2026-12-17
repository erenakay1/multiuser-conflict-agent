"""Simülasyon döngüsü: bir senaryoyu agent + simüle kullanıcılarla baştan sona oynatır.

Akış:
1. Senaryonun sabit (scripted) kullanıcı mesajları sırayla agent'a verilir.
2. Agent kesintili bir eylem (soru / uzlaşma / oylama) döndürürse hedeflenen simüle kullanıcılar
   LLM ile yanıt verir; yanıtlar da agent'a verilir. Kesinti sayısı `max_interruptions` ile
   sınırlıdır (sonsuz döngü olmasın diye); `max_turns` verilmişse oturum o kadar mesaja
   ulaştıktan sonra da yanıt istenmez.
3. Sohbet bitince agent planı üretir; görev başarısı ve kullanıcı memnuniyeti ölçülür.

`gold_constraints=True` iken sabit mesajların kısıtları senaryodaki altın kısıtlardan alınır
(çıkarıcı hatası devre dışı); simüle kullanıcı yanıtları her zaman çıkarıcıdan geçer.
"""

from __future__ import annotations

import time

from mucon.agent.planner_agent import PlannerAgent
from mucon.env.event_planning import VenueDB
from mucon.eval.metrics import task_success
from mucon.schemas import Action, Message, RunResult, Scenario, Session, TokenUsage
from mucon.sim.simulated_user import SimulatedUser


def _sum_usage(*usages: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=sum(u.prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
    )


class Episode:
    """Tek (senaryo × strateji × dedektör) koşusu."""

    def __init__(
        self,
        scenario: Scenario,
        agent: PlannerAgent,
        users: list[SimulatedUser],
        venue_db: VenueDB,
        *,
        gold_constraints: bool = True,
        max_interruptions: int = 2,
        max_turns: int | None = None,
    ) -> None:
        self.scenario = scenario
        self.agent = agent
        self.users = users
        self.db = venue_db
        self.gold_constraints = gold_constraints
        self.max_interruptions = max_interruptions
        self.max_turns = max_turns  # oturum bu kadar mesaja ulaşınca simüle yanıt istenmez
        self.n_interruptions = 0
        self._llms = {id(agent.extractor.llm): agent.extractor.llm}
        self._llms.update({id(u.llm): u.llm for u in users})
        self._usage0 = {k: llm.total_usage for k, llm in self._llms.items()}
        self.session = Session(
            id=f"{scenario.id}-{agent.strategy.name}-{agent.detector.name}",
            scenario_id=scenario.id,
            users=[p.user for p in scenario.personas],
        )

    def _handle(self, message: Message, *, scripted: bool) -> None:
        gold = None
        if scripted and self.gold_constraints:
            gold = [c for c in self.scenario.gold_constraints if c.source_message_id == message.id]
        action = self.agent.on_message(self.session, message, constraints=gold)
        if self.max_turns is not None and len(self.session.messages) >= self.max_turns:
            return
        if action.is_interruption and self.n_interruptions < self.max_interruptions:
            self.n_interruptions += 1
            self._replies(action)

    def _replies(self, action: Action) -> None:
        for user in self.users:
            reply = user.respond(self.session, action)
            if reply is None:
                continue
            k = sum(1 for m in self.session.messages if m.id.startswith("r")) + 1
            reply = reply.model_copy(update={"id": f"r{k}", "turn": len(self.session.messages)})
            self._handle(reply, scripted=False)

    def run(self, *, run_id: str, experiment: str, seed: int) -> RunResult:
        start = time.perf_counter()
        error: str | None = None
        try:
            for m in self.scenario.user_messages():
                self._handle(
                    m.model_copy(update={"turn": len(self.session.messages)}), scripted=True
                )
            plan = self.agent.finalize(self.session)
        except Exception as e:  # tek koşunun hatası tüm deneyi durdurmasın
            error = f"{type(e).__name__}: {e}"
            plan = None
        used = [
            TokenUsage(
                prompt_tokens=llm.total_usage.prompt_tokens - self._usage0[k].prompt_tokens,
                completion_tokens=llm.total_usage.completion_tokens
                - self._usage0[k].completion_tokens,
            )
            for k, llm in self._llms.items()
        ]
        return RunResult(
            run_id=run_id,
            experiment=experiment,
            scenario_id=self.scenario.id,
            strategy=self.agent.strategy.name,
            detector=self.agent.detector.name,
            seed=seed,
            plan=plan,
            task_success=plan is not None and task_success(plan, self.scenario, self.db),
            user_satisfaction={u.user_id: u.satisfaction(plan) for u in self.users}
            if plan is not None
            else {},
            n_turns=len(self.session.messages),
            n_interruptions=sum(a.is_interruption for a in self.agent.actions),
            latency_s=time.perf_counter() - start,
            usage=_sum_usage(*used),
            detected_conflicts=list(self.agent.conflicts.values()),
            error=error,
        )
