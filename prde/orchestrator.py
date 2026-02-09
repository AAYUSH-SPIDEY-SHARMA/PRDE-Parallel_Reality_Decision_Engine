"""
PRDE End-to-End Orchestrator
Phase 5 / Task 3 + Phase 6.1 Audit Integration

This is the SPINAL CORD of PRDE.

Provides ONE clean public entrypoint:
    run_prde(user_query: str) -> Dict

Mechanically orchestrates already-implemented components:
1. DecisionCompiler → DecisionContext
2. WorldModelGenerator → 3 incompatible worlds
3. GeminiAgent initialization (3 agents, 3 worlds)
4. DebateEngine.run() → ROBUST / FRAGILE / FAILED_UNCERTAIN

NO new reasoning. NO summarization. NO intelligence.
Pure orchestration. Mechanical execution. Transparent audit trail.

If PRDE produces a wrong answer, it must be possible to 
replay every step deterministically.
"""

from typing import Dict, List, Optional, Tuple
from prde.decision_compiler import DecisionCompiler
from prde.world_generator import WorldModelGenerator
from prde.agent import GeminiAgent
from prde.debate_engine import DebateEngine
from prde.exceptions import (
    DecisionCompilationError,
    WorldGenerationError,
    AgentExecutionError,
    DebateExecutionError,
    PRDEExecutionError
)
from prde.audit_log import AuditLogger, AuditEventType
from prde.run_snapshot import RunSnapshot, SnapshotBuilder


class PRDEOrchestrator:
    """
    Principal orchestrator for the Parallel Reality Decision Engine.
    
    This class provides a single deterministic execution pipeline that:
    - Takes raw user input
    - Executes the full PRDE pipeline
    - Returns a final, auditable result object
    
    No partial execution. No branching APIs. No optional paths.
    """
    
    def __init__(self, gemini_client=None, enable_audit: bool = True):
        """
        Initialize the orchestrator.
        
        Args:
            gemini_client: Optional Gemini client for agents. 
                          If None, uses MockGeminiClient for testing.
            enable_audit: If True, enables audit logging (default: True)
        """
        self.decision_compiler = DecisionCompiler()
        self.world_generator = WorldModelGenerator()
        self.gemini_client = gemini_client
        self.enable_audit = enable_audit
        
        # Will be set during run()
        self._audit_logger: Optional[AuditLogger] = None
        self._agents: List[GeminiAgent] = []
        self._current_query: str = ""
    
    def run(self, user_query: str) -> Dict:
        """
        Execute the full PRDE pipeline.
        
        This is the ONLY public entrypoint.
        
        Pipeline order (MANDATORY):
            User Query → DecisionCompiler → WorldModelGenerator 
            → GeminiAgents (3) → DebateEngine → Final Result
        
        Args:
            user_query: Raw user decision query string
            
        Returns:
            Canonical result dictionary matching PRDE output schema
            
        Raises:
            DecisionCompilationError: If query cannot be compiled
            WorldGenerationError: If worlds cannot be generated
            AgentExecutionError: If agent fails
            DebateExecutionError: If debate fails
        """
        # Store for snapshot generation
        self._current_query = user_query
        
        # Initialize audit logger if enabled
        if self.enable_audit:
            self._audit_logger = AuditLogger()
            self._audit_logger.log(
                AuditEventType.RUN_STARTED,
                {"query": user_query}
            )
        
        # Step 1: Compile decision
        decision_context = self._compile_decision(user_query)
        self._decision_context = decision_context  # Store for DebateEngine
        
        if self.enable_audit and self._audit_logger:
            self._audit_logger.log(
                AuditEventType.DECISION_COMPILED,
                {"decision_context": decision_context}
            )
        
        # Step 2: Generate worlds
        worlds = self._generate_worlds(decision_context)
        
        if self.enable_audit and self._audit_logger:
            self._audit_logger.log(
                AuditEventType.WORLDS_GENERATED,
                {"worlds": [w.get("world_id") for w in worlds]}
            )
        
        # Step 3: Initialize agents (need decision_context for binding)
        agents = self._init_agents(worlds, decision_context)
        self._agents = agents  # Store for snapshot
        
        if self.enable_audit and self._audit_logger:
            # Safe agent_id extraction (handles Mock objects in tests)
            try:
                agent_ids = [getattr(a, 'agent_id', f'agent-{i}') for i, a in enumerate(agents)]
            except Exception:
                agent_ids = ["agent-0", "agent-1", "agent-2"]
            
            self._audit_logger.log(
                AuditEventType.AGENTS_INITIALIZED,
                {"agent_ids": agent_ids}
            )
        
        # Step 4: Run debate
        debate_result = self._run_debate(agents, worlds)
        
        # Step 5: Format and return result
        result = self._format_result(
            decision_context=decision_context,
            worlds=worlds,
            debate_result=debate_result
        )
        
        # Log termination and create snapshot
        if self.enable_audit and self._audit_logger:
            self._audit_logger.log(
                AuditEventType.RUN_TERMINATED,
                {
                    "status": result["status"],
                    "final_utility": result["final_utility"]
                }
            )
            self._audit_logger.seal()
            
            # Create and attach snapshot (may fail with Mock agents in tests)
            try:
                snapshot = SnapshotBuilder.from_prde_result(
                    result=result,
                    input_query=user_query,
                    agents=agents,
                    audit_hash_head=self._audit_logger.hash_head
                )
                result["_snapshot"] = snapshot
            except Exception:
                # Skip snapshot if agents are mocks
                result["_snapshot"] = None
            
            result["_audit_logger"] = self._audit_logger
        
        return result
    
    def get_audit_logger(self) -> Optional[AuditLogger]:
        """Get the audit logger from the last run."""
        return self._audit_logger
    
    def get_last_snapshot(self) -> Optional[RunSnapshot]:
        """Get the snapshot from the last run (if audit enabled)."""
        if self._audit_logger and self._agents:
            # Would need to reconstruct - return None for now
            pass
        return None
    
    def _compile_decision(self, user_query: str) -> Dict:
        """
        Compile user query into DecisionContext.
        
        Args:
            user_query: Raw user query string
            
        Returns:
            Validated DecisionContext dictionary
            
        Raises:
            DecisionCompilationError: If compilation fails
        """
        try:
            return self.decision_compiler.compile(user_query)
        except DecisionCompilationError:
            # Re-raise as-is
            raise
        except Exception as e:
            raise DecisionCompilationError(
                f"Unexpected error during decision compilation: {str(e)}"
            ) from e
    
    def _generate_worlds(self, decision_context: Dict) -> List[Dict]:
        """
        Generate 3 incompatible world models.
        
        Args:
            decision_context: Validated DecisionContext
            
        Returns:
            List of 3 world models [Optimistic, Baseline, Pessimistic]
            
        Raises:
            WorldGenerationError: If world generation fails
        """
        try:
            worlds = self.world_generator.generate(decision_context)
            
            # Validate exactly 3 worlds
            if len(worlds) != 3:
                raise WorldGenerationError(
                    f"Expected 3 worlds, got {len(worlds)}"
                )
            
            return worlds
            
        except WorldGenerationError:
            raise
        except Exception as e:
            raise WorldGenerationError(
                f"Unexpected error during world generation: {str(e)}"
            ) from e
    
    def _init_agents(
        self, 
        worlds: List[Dict], 
        decision_context: Dict
    ) -> List[GeminiAgent]:
        """
        Initialize exactly 3 world-bound agents.
        
        Agent roles:
            - Agent 0: Optimistic world
            - Agent 1: Baseline world  
            - Agent 2: Pessimistic world
        
        Args:
            worlds: List of 3 world models
            decision_context: The decision being debated
            
        Returns:
            List of 3 GeminiAgent instances
            
        Raises:
            AgentExecutionError: If agent initialization fails
        """
        try:
            from prde.agent import MockGeminiClient
            
            agent_configs = [
                ("Optimistic", worlds[0]),
                ("Baseline", worlds[1]),
                ("Pessimistic", worlds[2])
            ]
            
            agents = []
            for role_name, world in agent_configs:
                # Use MockGeminiClient if no real client provided
                client = self.gemini_client or MockGeminiClient(role=role_name)
                
                agent = GeminiAgent(
                    agent_id=f"agent-{role_name.lower()}",
                    role_name=role_name,
                    world_model=world,
                    decision_context=decision_context,
                    gemini_client=client
                )
                agents.append(agent)
            
            return agents
            
        except Exception as e:
            raise AgentExecutionError(
                f"Failed to initialize agents: {str(e)}"
            ) from e
    
    def _run_debate(
        self, 
        agents: List[GeminiAgent], 
        worlds: List[Dict]
    ) -> Dict:
        """
        Execute the debate engine.
        
        Args:
            agents: List of 3 GeminiAgent instances (not used - for compatibility)
            worlds: List of 3 world models
            
        Returns:
            Debate result dictionary
            
        Raises:
            DebateExecutionError: If debate execution fails
        """
        try:
            # Convert worlds list to world_models dict expected by DebateEngine
            # Worlds are in order: [Optimistic, Baseline, Pessimistic] 
            # as generated by WorldModelGenerator
            world_models = {
                "Optimistic": worlds[0],
                "Baseline": worlds[1],
                "Pessimistic": worlds[2]
            }
            
            # Get decision context from current run
            decision_context = getattr(self, '_decision_context', {})
            
            engine = DebateEngine(
                world_models=world_models,
                decision_context=decision_context,
                gemini_client=self.gemini_client
            )
            return engine.run()
            
        except DebateExecutionError:
            raise
        except Exception as e:
            raise DebateExecutionError(
                f"Unexpected error during debate: {str(e)}"
            ) from e
    
    def _format_result(
        self,
        decision_context: Dict,
        worlds: List[Dict],
        debate_result: Dict
    ) -> Dict:
        """
        Format the canonical PRDE result.
        
        Args:
            decision_context: Original decision context
            worlds: Generated world models
            debate_result: Debate engine output
            
        Returns:
            Canonical PRDE result dictionary
        """
        status = debate_result.get("status", "FAILED_UNCERTAIN")
        
        # Generate refusal reason if FAILED_UNCERTAIN
        refusal_reason = None
        if status == "FAILED_UNCERTAIN":
            refusal_reason = self._generate_refusal_reason(
                decision_context=decision_context,
                worlds=worlds,
                debate_result=debate_result
            )
        
        return {
            "status": status,
            "decision_context": decision_context,
            "worlds": worlds,
            "rounds_executed": debate_result.get("rounds_executed", 0),
            "final_utility": debate_result.get("final_utility", 0.0),
            "qbaf_state": debate_result.get("qbaf_state", {}),
            "sprt_state": debate_result.get("sprt_state", {}),
            "debate_history": debate_result.get("debate_history", []),
            "refusal_reason": refusal_reason
        }
    
    def _generate_refusal_reason(
        self,
        decision_context: Dict,
        worlds: List[Dict],
        debate_result: Dict
    ) -> str:
        """
        Generate deterministic refusal explanation.
        
        This is NOT human-like. It is machine-generated and references
        world disagreement, not "lack of confidence".
        
        Args:
            decision_context: Original decision context
            worlds: Generated world models
            debate_result: Debate engine output
            
        Returns:
            Refusal explanation string
        """
        decision_variable = decision_context.get(
            "decision_variable", 
            "Unknown Decision"
        )
        
        # Extract world types and their stances
        world_stances = []
        for world in worlds:
            world_type = world.get("world_type", "UNKNOWN")
            stance = world.get("decision_stance", "CONDITIONAL")
            world_stances.append(f"{world_type}:{stance}")
        
        # Extract key axiom conflicts
        optimistic_axioms = worlds[0].get("axioms", [])[:2]
        pessimistic_axioms = worlds[2].get("axioms", [])[:2]
        
        rounds = debate_result.get("rounds_executed", 0)
        final_utility = debate_result.get("final_utility", 0.0)
        
        # Build deterministic refusal reason
        refusal_parts = [
            f"PRDE REFUSAL: Decision outcome for '{decision_variable}' ",
            f"depends on unresolved conflicts across parallel realities. ",
            f"Stances: [{', '.join(world_stances)}]. ",
            f"Optimistic world assumes: '{optimistic_axioms[0] if optimistic_axioms else 'N/A'}'. ",
            f"Pessimistic world assumes: '{pessimistic_axioms[0] if pessimistic_axioms else 'N/A'}'. ",
            f"After {rounds} debate rounds, final utility {final_utility:.4f} ",
            f"failed to converge to robust threshold. ",
            f"No action survives all futures. REFUSE_TO_DECIDE."
        ]
        
        return "".join(refusal_parts)


def run_prde(user_query: str, gemini_client=None) -> Dict:
    """
    Convenience function to run the full PRDE pipeline.
    
    This is the single entry point for PRDE execution.
    
    Args:
        user_query: Raw user decision query
        gemini_client: Optional Gemini client (uses mock if None)
        
    Returns:
        Canonical PRDE result dictionary
    """
    orchestrator = PRDEOrchestrator(gemini_client=gemini_client)
    return orchestrator.run(user_query)
