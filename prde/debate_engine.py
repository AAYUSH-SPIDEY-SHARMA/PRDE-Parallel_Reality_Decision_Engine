"""
PRDE Debate Engine
Phase 4 / Task 3

This module implements the Debate Orchestrator that:
- Instantiates exactly 3 GeminiAgents (Baseline, Optimistic, Pessimistic)
- Runs a round-based adversarial loop
- Updates QBAF after each round
- Checks SPRT for convergence
- Terminates ONLY when SPRT says so

The Debate Engine is MECHANICAL, DETERMINISTIC, and DUMB.
It never decides. It only executes protocol.

Core Philosophy: Conflict is information. Agreement is suspicious.
"""

from typing import Dict, List, Optional, Any
from prde.agent import GeminiAgent, MockGeminiClient
from prde.qbaf import QBAFGraph
from prde.sprt import SPRTDetector, ConvergenceStatus


# Hard-coded configuration (DO NOT MODIFY)
MAX_ROUNDS = 10
AGENT_ORDER = ["Baseline", "Optimistic", "Pessimistic"]


class DebateEngineError(Exception):
    """Base exception for debate engine errors."""
    pass


class DebateAbortedError(DebateEngineError):
    """Raised when debate must be aborted due to critical failure."""
    pass


class DebateEngine:
    """
    Mechanical Debate Orchestrator for PRDE.
    
    This engine is DUMB:
    - It does not interpret arguments
    - It does not reweight confidence
    - It does not override agent decisions
    - It merely enforces protocol
    
    The engine wires together:
    - 3 GeminiAgents (Baseline, Optimistic, Pessimistic)
    - QBAFGraph (quantitative argumentation)
    - SPRTDetector (statistical convergence)
    """
    
    def __init__(
        self,
        world_models: Dict[str, Dict],
        decision_context: Dict,
        gemini_client: Any
    ):
        """
        Initialize the Debate Engine.
        
        Args:
            world_models: Dict mapping role names to world models
                         Must have keys: "Baseline", "Optimistic", "Pessimistic"
            decision_context: The decision being debated
            gemini_client: Gemini API client (or mock for testing)
        
        Raises:
            DebateEngineError: If world_models doesn't have all required roles
        """
        # Validate world models
        for role in AGENT_ORDER:
            if role not in world_models:
                raise DebateEngineError(f"Missing world model for role: {role}")
        
        # Initialize agents in fixed order
        self.agents: List[GeminiAgent] = []
        for role in AGENT_ORDER:
            agent = GeminiAgent(
                agent_id=f"agent-{role.lower()}",
                role_name=role,
                world_model=world_models[role],
                decision_context=decision_context,
                gemini_client=gemini_client
            )
            self.agents.append(agent)
        
        # Initialize QBAF graph
        self.qbaf = QBAFGraph()
        
        # Initialize SPRT detector
        self.sprt = SPRTDetector()
        
        # Debate state
        self.history: List[Dict] = []  # Append-only argument transcript
        self.round_index: int = 0
        self._is_complete: bool = False
        self._final_status: Optional[str] = None
    
    def _sanitize_history(self) -> List[Dict]:
        """
        Sanitize history for agent consumption.
        
        Returns ONLY:
        - agent_id
        - claim
        - type
        
        NO weights, NO world info, NO signatures.
        """
        sanitized = []
        for entry in self.history:
            sanitized.append({
                "agent_id": entry.get("agent_id", "unknown"),
                "claim": entry.get("claim", ""),
                "type": entry.get("type", "SUPPORT")
            })
        return sanitized
    
    def _select_target(self, current_agent_id: str) -> Optional[str]:
        """
        Mechanical target selection for an agent.
        
        Strategy (NO INTELLIGENCE):
        1. Find strongest opposing argument (highest final_strength, different agent)
        2. If none, target most recent argument
        3. If still none, return None
        
        Args:
            current_agent_id: ID of the agent who needs a target
            
        Returns:
            argument_id of target, or None
        """
        if len(self.history) == 0:
            return None
        
        # Ensure QBAF strengths are computed
        if len(self.qbaf.nodes) > 0:
            self.qbaf.update_strengths()
        
        # Find strongest opposing argument
        best_target = None
        best_strength = -1.0
        
        for arg in self.history:
            arg_id = arg.get("argument_id")
            arg_agent = arg.get("agent_id")
            
            # Must be different agent
            if arg_agent == current_agent_id:
                continue
            
            # Get strength from QBAF
            if arg_id in self.qbaf.nodes:
                strength = self.qbaf.nodes[arg_id].get("final_strength", 0.5)
                if strength > best_strength:
                    best_strength = strength
                    best_target = arg_id
        
        # If no opposing argument found, target most recent
        if best_target is None and len(self.history) > 0:
            # Find most recent from different agent
            for arg in reversed(self.history):
                if arg.get("agent_id") != current_agent_id:
                    best_target = arg.get("argument_id")
                    break
        
        return best_target
    
    def _commit_argument(self, argument: Dict) -> None:
        """
        Commit an argument to history and QBAF.
        
        Args:
            argument: Validated argument dict
        """
        # Append to history
        self.history.append(argument)
        
        # Add node to QBAF
        self.qbaf.add_node(
            argument_id=argument["argument_id"],
            agent_id=argument["agent_id"],
            weight=argument["weight"]
        )
        
        # Add edge if target exists
        target_id = argument.get("target_argument_id")
        arg_type = argument.get("type", "SUPPORT")
        
        if target_id:
            self.qbaf.add_edge(
                source_id=argument["argument_id"],
                target_id=target_id,
                type_=arg_type
            )
    
    def _run_opening_round(self) -> None:
        """
        Execute opening round (Round 1).
        
        Each agent makes an opening statement with no target.
        SPRT is NOT checked after opening.
        """
        self.round_index = 1
        
        for agent in self.agents:
            # Generate opening argument
            argument = agent.generate_argument(
                turn_index=self.round_index,
                target_argument_id=None,
                public_history=[]
            )
            
            # Commit to history and QBAF
            self._commit_argument(argument)
    
    def _run_round(self) -> Optional[str]:
        """
        Execute a subsequent round (Round >= 2).
        
        Each agent:
        1. Gets assigned a target (mechanical selection)
        2. Generates argument
        3. Argument is committed to QBAF
        
        After all agents:
        1. QBAF strengths updated
        2. U_min computed
        3. SPRT updated
        
        Returns:
            Convergence status if SPRT converged, None otherwise
        """
        self.round_index += 1
        
        # Each agent takes a turn
        for agent in self.agents:
            # Mechanical target selection
            target_id = self._select_target(agent.agent_id)
            
            # Generate argument
            argument = agent.generate_argument(
                turn_index=self.round_index,
                target_argument_id=target_id,
                public_history=self._sanitize_history()
            )
            
            # Commit to history and QBAF
            self._commit_argument(argument)
        
        # End-of-round processing
        self.qbaf.update_strengths()
        u_min = self.qbaf.get_min_utility()
        
        # Update SPRT
        signal = self.sprt.update(u_min)
        status = signal["status"]
        
        # Check for convergence
        if status in ["CONVERGED_ROBUST", "CONVERGED_FRAGILE", "FAILED_UNCERTAIN"]:
            return status
        
        return None  # CONTINUE
    
    def run(self) -> Dict:
        """
        Execute the full debate protocol.
        
        Protocol:
        1. Opening round (no SPRT check)
        2. Subsequent rounds until SPRT converges or MAX_ROUNDS
        3. If MAX_ROUNDS reached without convergence → FAILED_UNCERTAIN
        
        Returns:
            {
                "status": "CONVERGED_ROBUST | CONVERGED_FRAGILE | FAILED_UNCERTAIN",
                "rounds_executed": int,
                "final_utility": float,
                "debate_history": [...],
                "qbaf_state": {...},
                "sprt_state": {...}
            }
        
        Raises:
            DebateAbortedError: On any critical failure
        """
        if self._is_complete:
            raise DebateEngineError("Debate already completed")
        
        try:
            # Opening round
            self._run_opening_round()
            
            # Update QBAF after opening
            self.qbaf.update_strengths()
            
            # Subsequent rounds
            final_status = None
            while self.round_index < MAX_ROUNDS:
                status = self._run_round()
                if status:
                    final_status = status
                    break
            
            # If MAX_ROUNDS reached without convergence
            if final_status is None:
                final_status = ConvergenceStatus.FAILED_UNCERTAIN.value
            
            self._is_complete = True
            self._final_status = final_status
            
            # Compute final utility
            final_utility = self.qbaf.get_min_utility()
            
            return {
                "status": final_status,
                "rounds_executed": self.round_index,
                "final_utility": final_utility,
                "debate_history": self.history,
                "qbaf_state": self.qbaf.get_graph_state(),
                "sprt_state": self.sprt.get_state()
            }
            
        except Exception as e:
            raise DebateAbortedError(f"Debate aborted: {e}") from e
    
    def get_state(self) -> Dict:
        """Get current debate state for debugging."""
        return {
            "round_index": self.round_index,
            "is_complete": self._is_complete,
            "final_status": self._final_status,
            "argument_count": len(self.history),
            "agents": [a.agent_id for a in self.agents]
        }


def create_debate_engine(
    world_models: Dict[str, Dict],
    decision_context: Dict,
    use_mock: bool = True
) -> DebateEngine:
    """
    Factory function to create a DebateEngine.
    
    Args:
        world_models: Dict mapping role names to world models
        decision_context: The decision being debated
        use_mock: If True, use MockGeminiClient (for testing)
        
    Returns:
        Configured DebateEngine
    """
    if use_mock:
        # For testing, create role-specific mock clients
        from prde.agent import MockGeminiClient
        
        # Use a shared mock client that can handle all roles
        class MultiRoleMockClient:
            def __init__(self):
                self.call_count = 0
                self._role_map = {}
            
            def set_role_for_agent(self, agent_id: str, role: str):
                self._role_map[agent_id] = role
            
            @property
            def models(self):
                return MockGeminiClient("Baseline").models
        
        client = MultiRoleMockClient()
    else:
        # Real Gemini client should be passed in
        raise DebateEngineError("Real Gemini client must be provided when use_mock=False")
    
    return DebateEngine(
        world_models=world_models,
        decision_context=decision_context,
        gemini_client=client
    )
