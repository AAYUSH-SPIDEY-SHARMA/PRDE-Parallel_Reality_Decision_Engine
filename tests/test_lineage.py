"""
PRDE Policy & Model Lineage Lock Tests
Phase 6.2 / Test Suite 4

Tests for:
- LineageConfig creation
- Hash computation
- Verification
- Field-level diff
- Snapshot embedding
"""

import pytest

from prde.security.lineage import (
    LineageConfig,
    LineageLock,
    LineageError,
    LineageMismatchError,
    LineageSwapDetected,
    create_lineage_from_snapshot,
    verify_lineage_match
)


# Test fixtures

@pytest.fixture
def sample_config():
    """Create a sample lineage config."""
    return LineageConfig(
        model_id="gemini-1.5-pro",
        model_version="001",
        policy_bundle_hash="policy123",
        tool_permissions=["search", "calculator"],
        safety_rules_hash="safety456"
    )


@pytest.fixture
def alternative_config():
    """Config with different model."""
    return LineageConfig(
        model_id="gemini-1.5-flash",
        model_version="001",
        policy_bundle_hash="policy123",
        tool_permissions=["search", "calculator"],
        safety_rules_hash="safety456"
    )


# LineageConfig Tests

class TestLineageConfig:
    """Tests for LineageConfig dataclass."""
    
    def test_config_creation(self, sample_config):
        """Config creates with all fields."""
        assert sample_config.model_id == "gemini-1.5-pro"
        assert sample_config.model_version == "001"
    
    def test_config_sorts_permissions(self):
        """Config sorts tool permissions."""
        config = LineageConfig(
            model_id="test",
            model_version="1",
            policy_bundle_hash="",
            tool_permissions=["z_tool", "a_tool"],
            safety_rules_hash=""
        )
        
        assert config.tool_permissions == ["a_tool", "z_tool"]
    
    def test_config_to_dict(self, sample_config):
        """Config converts to dict."""
        d = sample_config.to_dict()
        
        assert isinstance(d, dict)
        assert d["model_id"] == "gemini-1.5-pro"
    
    def test_config_from_dict(self, sample_config):
        """Config creates from dict."""
        d = sample_config.to_dict()
        recreated = LineageConfig.from_dict(d)
        
        assert recreated.model_id == sample_config.model_id
        assert recreated.model_version == sample_config.model_version


# LineageLock Construction Tests

class TestLineageLockConstruction:
    """Tests for LineageLock construction."""
    
    def test_lock_initializes(self, sample_config):
        """Lock initializes with config."""
        lock = LineageLock(sample_config)
        assert lock.config == sample_config
    
    def test_lock_exposes_config(self, sample_config):
        """Lock exposes config property."""
        lock = LineageLock(sample_config)
        assert lock.config.model_id == "gemini-1.5-pro"


# Hash Computation Tests

class TestHashComputation:
    """Tests for lineage hash computation."""
    
    def test_hash_is_string(self, sample_config):
        """Hash is a string."""
        lock = LineageLock(sample_config)
        hash_val = lock.compute_lineage_hash()
        
        assert isinstance(hash_val, str)
    
    def test_hash_is_sha256_length(self, sample_config):
        """Hash is SHA256 length (64 hex chars)."""
        lock = LineageLock(sample_config)
        hash_val = lock.compute_lineage_hash()
        
        assert len(hash_val) == 64
    
    def test_hash_is_deterministic(self, sample_config):
        """Same config produces same hash."""
        lock1 = LineageLock(sample_config)
        lock2 = LineageLock(sample_config)
        
        assert lock1.compute_lineage_hash() == lock2.compute_lineage_hash()
    
    def test_different_config_different_hash(self, sample_config, alternative_config):
        """Different configs produce different hashes."""
        lock1 = LineageLock(sample_config)
        lock2 = LineageLock(alternative_config)
        
        assert lock1.compute_lineage_hash() != lock2.compute_lineage_hash()


# Verification Tests

class TestVerification:
    """Tests for lineage verification."""
    
    def test_verify_matches_own_hash(self, sample_config):
        """Lock verifies against its own hash."""
        lock = LineageLock(sample_config)
        hash_val = lock.compute_lineage_hash()
        
        assert lock.verify_against(hash_val) is True
    
    def test_verify_fails_different_hash(self, sample_config):
        """Lock fails verification against different hash."""
        lock = LineageLock(sample_config)
        
        assert lock.verify_against("wrong_hash") is False


# Diff Tests

class TestDiff:
    """Tests for field-level diff."""
    
    def test_identical_configs_no_diff(self, sample_config):
        """Identical configs have no diff."""
        lock = LineageLock(sample_config)
        other = LineageConfig.from_dict(sample_config.to_dict())
        
        diff = lock.diff(other)
        
        assert len(diff) == 0
    
    def test_different_model_id_in_diff(self, sample_config, alternative_config):
        """Different model_id appears in diff."""
        lock = LineageLock(sample_config)
        diff = lock.diff(alternative_config)
        
        assert "model_id" in diff
        assert diff["model_id"]["expected"] == "gemini-1.5-pro"
        assert diff["model_id"]["actual"] == "gemini-1.5-flash"
    
    def test_diff_shows_expected_and_actual(self, sample_config, alternative_config):
        """Diff shows expected and actual values."""
        lock = LineageLock(sample_config)
        diff = lock.diff(alternative_config)
        
        for field, values in diff.items():
            assert "expected" in values
            assert "actual" in values


# Snapshot Embedding Tests

class TestSnapshotEmbedding:
    """Tests for embedding lineage in snapshots."""
    
    def test_embed_adds_hash(self, sample_config):
        """Embedding adds lineage hash."""
        lock = LineageLock(sample_config)
        snapshot_dict = {"data": "test"}
        
        result = lock.embed_in_snapshot(snapshot_dict)
        
        assert "_lineage_hash" in result
    
    def test_embed_adds_config(self, sample_config):
        """Embedding adds lineage config."""
        lock = LineageLock(sample_config)
        snapshot_dict = {"data": "test"}
        
        result = lock.embed_in_snapshot(snapshot_dict)
        
        assert "_lineage_config" in result
    
    def test_verify_snapshot_success(self, sample_config):
        """Snapshot verification succeeds with correct hash."""
        lock = LineageLock(sample_config)
        snapshot_dict = lock.embed_in_snapshot({})
        
        result = lock.verify_snapshot(snapshot_dict)
        
        assert result["verified"] is True
    
    def test_verify_snapshot_fails_wrong_hash(self, sample_config, alternative_config):
        """Snapshot verification fails with wrong hash."""
        lock1 = LineageLock(sample_config)
        lock2 = LineageLock(alternative_config)
        
        snapshot_dict = lock2.embed_in_snapshot({})
        result = lock1.verify_snapshot(snapshot_dict)
        
        assert result["verified"] is False


# Convenience Function Tests

class TestConvenienceFunctions:
    """Tests for convenience functions."""
    
    def test_create_lineage_from_snapshot(self, sample_config):
        """Create lineage from embedded snapshot."""
        lock = LineageLock(sample_config)
        snapshot_dict = lock.embed_in_snapshot({})
        
        recreated = create_lineage_from_snapshot(snapshot_dict)
        
        assert recreated is not None
        assert recreated.compute_lineage_hash() == lock.compute_lineage_hash()
    
    def test_create_lineage_returns_none_if_missing(self):
        """Returns None if no lineage in snapshot."""
        result = create_lineage_from_snapshot({})
        assert result is None
    
    def test_verify_lineage_match_identical(self, sample_config):
        """Matching snapshots verify successfully."""
        lock = LineageLock(sample_config)
        s1 = lock.embed_in_snapshot({})
        s2 = lock.embed_in_snapshot({})
        
        result = verify_lineage_match(s1, s2)
        
        assert result["verified"] is True
    
    def test_verify_lineage_match_different(self, sample_config, alternative_config):
        """Different lineages fail verification."""
        lock1 = LineageLock(sample_config)
        lock2 = LineageLock(alternative_config)
        
        s1 = lock1.embed_in_snapshot({})
        s2 = lock2.embed_in_snapshot({})
        
        result = verify_lineage_match(s1, s2)
        
        assert result["verified"] is False
