"""
PRDE Run Snapshot
Phase 6.1 / Task 2

Immutable artifact representing a complete PRDE run.

The snapshot captures:
- Full input and decision context
- All world models (deep copies)
- Agent configurations
- Complete debate history
- Final QBAF and SPRT state
- Final status and refusal reason
- Audit hash head for chain verification

Once created, a snapshot is READ-ONLY.
It can be serialized to JSON for persistence.
"""

import json
import uuid
import copy
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field


class SnapshotError(Exception):
    """Base exception for snapshot errors."""
    pass


class SnapshotImmutabilityError(SnapshotError):
    """Raised when attempting to modify an immutable snapshot."""
    pass


class SnapshotSerializationError(SnapshotError):
    """Raised when snapshot cannot be serialized."""
    pass


def canonical_json(obj: Any) -> str:
    """
    Produce canonical JSON string.
    
    Canonical JSON has:
    - Sorted keys
    - No whitespace
    - Consistent encoding
    """
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def deep_copy(obj: Any) -> Any:
    """Create a deep copy using JSON serialization."""
    return json.loads(json.dumps(obj))


@dataclass
class AgentSnapshot:
    """Snapshot of an agent's state."""
    agent_id: str
    role: str
    world_id: str
    thought_signature_chain: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "world_id": self.world_id,
            "thought_signature_chain": list(self.thought_signature_chain)
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AgentSnapshot':
        """Create from dictionary."""
        return cls(
            agent_id=data["agent_id"],
            role=data["role"],
            world_id=data["world_id"],
            thought_signature_chain=data["thought_signature_chain"]
        )


class RunSnapshot:
    """
    Immutable snapshot of a complete PRDE run.
    
    This is the canonical artifact for:
    - Audit trails
    - Replay verification
    - Forensic analysis
    - Third-party verification
    
    Once created, cannot be modified.
    """
    
    def __init__(
        self,
        run_id: str,
        input_query: str,
        decision_context: Dict[str, Any],
        world_models: List[Dict[str, Any]],
        agents: List[AgentSnapshot],
        debate_history: List[Dict[str, Any]],
        qbaf_state: Dict[str, Any],
        sprt_state: Dict[str, Any],
        final_status: str,
        final_utility: float,
        refusal_reason: Optional[str],
        audit_hash_head: Optional[str],
        created_at_utc: Optional[str] = None
    ):
        """
        Create immutable snapshot.
        
        All data is deep-copied to prevent external modification.
        """
        self._run_id = run_id
        self._input_query = input_query
        self._decision_context = deep_copy(decision_context)
        self._world_models = deep_copy(world_models)
        self._agents = [AgentSnapshot(**a.to_dict()) if isinstance(a, AgentSnapshot) 
                       else AgentSnapshot.from_dict(a) for a in agents]
        self._debate_history = deep_copy(debate_history)
        self._qbaf_state = deep_copy(qbaf_state)
        self._sprt_state = deep_copy(sprt_state)
        self._final_status = final_status
        self._final_utility = float(final_utility)
        self._refusal_reason = refusal_reason
        self._audit_hash_head = audit_hash_head
        self._created_at_utc = created_at_utc or datetime.now(timezone.utc).isoformat()
        
        # Mark as frozen
        self._frozen = True
    
    # Read-only properties
    @property
    def run_id(self) -> str:
        return self._run_id
    
    @property
    def input_query(self) -> str:
        return self._input_query
    
    @property
    def decision_context(self) -> Dict[str, Any]:
        return deep_copy(self._decision_context)
    
    @property
    def world_models(self) -> List[Dict[str, Any]]:
        return deep_copy(self._world_models)
    
    @property
    def agents(self) -> List[AgentSnapshot]:
        return [AgentSnapshot(**a.to_dict()) for a in self._agents]
    
    @property
    def debate_history(self) -> List[Dict[str, Any]]:
        return deep_copy(self._debate_history)
    
    @property
    def qbaf_state(self) -> Dict[str, Any]:
        return deep_copy(self._qbaf_state)
    
    @property
    def sprt_state(self) -> Dict[str, Any]:
        return deep_copy(self._sprt_state)
    
    @property
    def final_status(self) -> str:
        return self._final_status
    
    @property
    def final_utility(self) -> float:
        return self._final_utility
    
    @property
    def refusal_reason(self) -> Optional[str]:
        return self._refusal_reason
    
    @property
    def audit_hash_head(self) -> Optional[str]:
        return self._audit_hash_head
    
    @property
    def created_at_utc(self) -> str:
        return self._created_at_utc
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary.
        
        Returns a deep copy to prevent modification.
        """
        return {
            "run_id": self._run_id,
            "input_query": self._input_query,
            "decision_context": deep_copy(self._decision_context),
            "world_models": deep_copy(self._world_models),
            "agents": [a.to_dict() for a in self._agents],
            "debate_history": deep_copy(self._debate_history),
            "qbaf_state": deep_copy(self._qbaf_state),
            "sprt_state": deep_copy(self._sprt_state),
            "final_status": self._final_status,
            "final_utility": self._final_utility,
            "refusal_reason": self._refusal_reason,
            "audit_hash_head": self._audit_hash_head,
            "created_at_utc": self._created_at_utc
        }
    
    def to_json(self) -> str:
        """
        Serialize to canonical JSON.
        
        Uses sorted keys and no whitespace for determinism.
        """
        try:
            return canonical_json(self.to_dict())
        except Exception as e:
            raise SnapshotSerializationError(f"Failed to serialize snapshot: {e}")
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RunSnapshot':
        """
        Create snapshot from dictionary.
        
        Args:
            data: Dictionary containing snapshot data
            
        Returns:
            New RunSnapshot instance
        """
        agents = [AgentSnapshot.from_dict(a) for a in data["agents"]]
        
        return cls(
            run_id=data["run_id"],
            input_query=data["input_query"],
            decision_context=data["decision_context"],
            world_models=data["world_models"],
            agents=agents,
            debate_history=data["debate_history"],
            qbaf_state=data["qbaf_state"],
            sprt_state=data["sprt_state"],
            final_status=data["final_status"],
            final_utility=data["final_utility"],
            refusal_reason=data["refusal_reason"],
            audit_hash_head=data["audit_hash_head"],
            created_at_utc=data.get("created_at_utc")
        )
    
    @classmethod
    def from_json(cls, json_str: str) -> 'RunSnapshot':
        """
        Deserialize from JSON string.
        
        Args:
            json_str: JSON string
            
        Returns:
            New RunSnapshot instance
        """
        data = json.loads(json_str)
        return cls.from_dict(data)
    
    def get_world_by_type(self, world_type: str) -> Optional[Dict[str, Any]]:
        """Get world model by type."""
        for world in self._world_models:
            if world.get("world_type") == world_type:
                return deep_copy(world)
        return None
    
    def get_rounds_executed(self) -> int:
        """Get number of debate rounds executed."""
        return self._sprt_state.get("rounds_executed", 0)
    
    def is_refusal(self) -> bool:
        """Check if run resulted in refusal."""
        return self._final_status == "FAILED_UNCERTAIN"
    
    def __eq__(self, other: Any) -> bool:
        """Check equality based on content."""
        if not isinstance(other, RunSnapshot):
            return False
        return self.to_json() == other.to_json()
    
    def __repr__(self) -> str:
        return f"RunSnapshot(run_id={self._run_id}, status={self._final_status})"


class SnapshotBuilder:
    """
    Builder for creating RunSnapshot from PRDE run result.
    
    Use this to construct snapshots from orchestrator output.
    """
    
    @staticmethod
    def from_prde_result(
        result: Dict[str, Any],
        input_query: str,
        agents: List[Any],
        audit_hash_head: Optional[str] = None
    ) -> RunSnapshot:
        """
        Build snapshot from PRDE orchestrator result.
        
        Args:
            result: Output from PRDEOrchestrator.run()
            input_query: Original user query
            agents: List of GeminiAgent instances
            audit_hash_head: Hash head from AuditLogger
            
        Returns:
            Immutable RunSnapshot
        """
        # Extract agent snapshots
        agent_snapshots = []
        for agent in agents:
            agent_snapshots.append(AgentSnapshot(
                agent_id=agent.agent_id,
                role=agent.role.value if hasattr(agent.role, 'value') else str(agent.role),
                world_id=agent.world_model.get("world_id", "unknown"),
                thought_signature_chain=getattr(agent, '_signature_history', [])
            ))
        
        return RunSnapshot(
            run_id=result["decision_context"].get("decision_id", str(uuid.uuid4())),
            input_query=input_query,
            decision_context=result["decision_context"],
            world_models=result["worlds"],
            agents=agent_snapshots,
            debate_history=result.get("debate_history", []),
            qbaf_state=result.get("qbaf_state", {}),
            sprt_state=result.get("sprt_state", {}),
            final_status=result["status"],
            final_utility=result.get("final_utility", 0.0),
            refusal_reason=result.get("refusal_reason"),
            audit_hash_head=audit_hash_head
        )
