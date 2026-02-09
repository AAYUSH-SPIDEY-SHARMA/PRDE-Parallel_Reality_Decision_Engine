"""
PRDE Policy & Model Lineage Lock
Phase 6.2 / System 4

Guarantees that the exact model, policy, and config used in a run
cannot be swapped, upgraded silently, or partially overridden.

Features:
- Hash model ID, version, policy bundle, tool permissions
- Embed lineage hash in snapshot and audit chain
- Detect model/policy swap attempts
- Field-level diff for explainability

Detects:
- Same output, different policy
- Same policy, different hidden parameters
- Model version drift
"""

import hashlib
import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict


class LineageError(Exception):
    """Base exception for lineage errors."""
    pass


class LineageMismatchError(LineageError):
    """Raised when lineage verification fails."""
    pass


class LineageSwapDetected(LineageError):
    """Raised when model/policy swap is detected."""
    pass


def canonical_json(obj: Any) -> str:
    """Canonical JSON for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def compute_hash(data: str) -> str:
    """SHA256 hash."""
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


@dataclass
class LineageConfig:
    """
    Configuration snapshot for model/policy lineage.
    
    All fields are hashed together to create a lineage fingerprint.
    Any change to any field produces a different hash.
    """
    model_id: str
    model_version: str
    policy_bundle_hash: str
    tool_permissions: List[str]
    safety_rules_hash: str
    temperature: float = 0.0
    max_tokens: int = 2048
    system_prompt_hash: Optional[str] = None
    
    def __post_init__(self):
        # Sort tool permissions for consistency
        self.tool_permissions = sorted(self.tool_permissions)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "policy_bundle_hash": self.policy_bundle_hash,
            "tool_permissions": self.tool_permissions,
            "safety_rules_hash": self.safety_rules_hash,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "system_prompt_hash": self.system_prompt_hash
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LineageConfig":
        """Create from dictionary."""
        return cls(
            model_id=data.get("model_id", "unknown"),
            model_version=data.get("model_version", "unknown"),
            policy_bundle_hash=data.get("policy_bundle_hash", ""),
            tool_permissions=data.get("tool_permissions", []),
            safety_rules_hash=data.get("safety_rules_hash", ""),
            temperature=data.get("temperature", 0.0),
            max_tokens=data.get("max_tokens", 2048),
            system_prompt_hash=data.get("system_prompt_hash")
        )


class LineageLock:
    """
    Lock and verify model/policy configuration.
    
    Creates a cryptographic lineage hash that changes if:
    - Model ID or version changes
    - Policy bundle changes
    - Tool permissions change
    - Safety rules change
    - Any hidden parameter changes
    """
    
    def __init__(self, config: LineageConfig):
        """
        Initialize lineage lock.
        
        Args:
            config: The configuration to lock
        """
        self._config = config
        self._lineage_hash: Optional[str] = None
    
    @property
    def config(self) -> LineageConfig:
        """Get the locked configuration."""
        return self._config
    
    def compute_lineage_hash(self) -> str:
        """
        Compute cryptographic lineage hash.
        
        Returns:
            SHA256 hash of the entire configuration
        """
        if self._lineage_hash is None:
            config_dict = self._config.to_dict()
            self._lineage_hash = compute_hash(canonical_json(config_dict))
        return self._lineage_hash
    
    def verify_against(self, other_hash: str) -> bool:
        """
        Verify this config matches another lineage hash.
        
        Args:
            other_hash: Hash to verify against
            
        Returns:
            True if hashes match
        """
        return self.compute_lineage_hash() == other_hash
    
    def diff(self, other: "LineageConfig") -> Dict[str, Dict[str, Any]]:
        """
        Field-level lineage mismatch reporting.
        
        Args:
            other: Another config to compare against
            
        Returns:
            Dictionary of fields that differ with old/new values
        """
        differences = {}
        
        self_dict = self._config.to_dict()
        other_dict = other.to_dict()
        
        all_keys = set(self_dict.keys()) | set(other_dict.keys())
        
        for key in all_keys:
            self_val = self_dict.get(key)
            other_val = other_dict.get(key)
            
            if self_val != other_val:
                differences[key] = {
                    "expected": self_val,
                    "actual": other_val
                }
        
        return differences
    
    def embed_in_snapshot(self, snapshot_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Embed lineage hash into a snapshot dictionary.
        
        Args:
            snapshot_dict: The snapshot dictionary to modify
            
        Returns:
            Modified dictionary with lineage hash
        """
        snapshot_dict["_lineage_hash"] = self.compute_lineage_hash()
        snapshot_dict["_lineage_config"] = self._config.to_dict()
        return snapshot_dict
    
    def embed_in_audit(self, audit_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Embed lineage hash into an audit event payload.
        
        Args:
            audit_payload: The audit payload to modify
            
        Returns:
            Modified payload with lineage hash
        """
        audit_payload["lineage_hash"] = self.compute_lineage_hash()
        return audit_payload
    
    def verify_snapshot(self, snapshot_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Verify a snapshot's lineage matches this lock.
        
        Args:
            snapshot_dict: Snapshot dictionary to verify
            
        Returns:
            Verification result
        """
        stored_hash = snapshot_dict.get("_lineage_hash")
        
        if not stored_hash:
            return {
                "verified": False,
                "error": "No lineage hash in snapshot"
            }
        
        matches = self.verify_against(stored_hash)
        
        result = {
            "verified": matches,
            "expected_hash": self.compute_lineage_hash(),
            "stored_hash": stored_hash
        }
        
        if not matches:
            # If there's stored config, compute diff
            stored_config = snapshot_dict.get("_lineage_config")
            if stored_config:
                other_config = LineageConfig.from_dict(stored_config)
                result["diff"] = self.diff(other_config)
        
        return result


def create_lineage_from_snapshot(snapshot_dict: Dict[str, Any]) -> Optional[LineageLock]:
    """
    Extract and recreate a LineageLock from a snapshot.
    
    Args:
        snapshot_dict: Snapshot dictionary with lineage info
        
    Returns:
        LineageLock if lineage info exists, None otherwise
    """
    config_dict = snapshot_dict.get("_lineage_config")
    if not config_dict:
        return None
    
    config = LineageConfig.from_dict(config_dict)
    return LineageLock(config)


def verify_lineage_match(
    snapshot1: Dict[str, Any], 
    snapshot2: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Verify two snapshots have matching lineage.
    
    Args:
        snapshot1: First snapshot
        snapshot2: Second snapshot
        
    Returns:
        Verification result with diff if mismatched
    """
    hash1 = snapshot1.get("_lineage_hash")
    hash2 = snapshot2.get("_lineage_hash")
    
    if not hash1 or not hash2:
        return {
            "verified": False,
            "error": "One or both snapshots missing lineage hash"
        }
    
    if hash1 == hash2:
        return {
            "verified": True,
            "lineage_hash": hash1
        }
    
    # Compute diff
    config1 = snapshot1.get("_lineage_config")
    config2 = snapshot2.get("_lineage_config")
    
    result = {
        "verified": False,
        "hash1": hash1,
        "hash2": hash2
    }
    
    if config1 and config2:
        lock1 = LineageLock(LineageConfig.from_dict(config1))
        result["diff"] = lock1.diff(LineageConfig.from_dict(config2))
    
    return result
