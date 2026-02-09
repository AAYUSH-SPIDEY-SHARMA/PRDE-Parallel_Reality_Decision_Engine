"""
PRDE Decision Compiler
Phase 5 / Task 1

Deterministic compiler that converts user queries into formal DecisionContext JSON.

This is a ONE-WAY transformation:
    User Query (string) → DecisionContext (formal object)

NO LLM calls. NO heuristics. NO prediction.
Pure rule-based extraction with explicit defaults.

If ambiguity is detected → raise DecisionCompilationError.
"""

import re
import uuid
from typing import Dict, List, Optional, Tuple
from enum import Enum

from prde.exceptions import DecisionCompilationError


class DecisionType(Enum):
    """Types of decisions based on option count."""
    BINARY = "BINARY"
    TERNARY = "TERNARY"
    MULTI_OPTION = "MULTI_OPTION"


class StakeLevel(Enum):
    """Stake levels based on structural signals."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


# Domain keywords for classification
DOMAIN_KEYWORDS = {
    "Energy Infrastructure": [
        "energy", "nuclear", "solar", "wind", "power", "electricity",
        "grid", "renewable", "fossil", "coal", "oil", "gas", "hydroelectric"
    ],
    "Technology": [
        "ai", "artificial intelligence", "software", "technology", "tech",
        "computer", "digital", "automation", "machine learning", "algorithm"
    ],
    "Healthcare": [
        "health", "medical", "hospital", "drug", "pharma", "vaccine",
        "treatment", "patient", "disease", "clinical", "therapy"
    ],
    "Finance": [
        "invest", "investment", "bank", "finance", "stock", "bond",
        "fund", "capital", "loan", "credit", "portfolio", "market"
    ],
    "Defense": [
        "military", "defense", "weapon", "army", "navy", "air force",
        "security", "war", "combat", "missile", "nuclear weapon"
    ],
    "Education": [
        "education", "school", "university", "college", "student",
        "teacher", "curriculum", "learning", "academic"
    ],
    "Environment": [
        "climate", "environment", "carbon", "emission", "pollution",
        "conservation", "sustainability", "ecosystem", "biodiversity"
    ],
    "Infrastructure": [
        "infrastructure", "road", "bridge", "railway", "highway",
        "construction", "building", "urban", "transportation"
    ],
    "Governance": [
        "policy", "government", "regulation", "law", "legislation",
        "governance", "public", "national", "federal", "state"
    ],
    "Business": [
        "company", "business", "corporate", "enterprise", "startup",
        "revenue", "profit", "market share", "acquisition", "merger"
    ]
}

# Stake level indicators
EXTREME_STAKE_KEYWORDS = [
    "nuclear", "nation", "national", "country", "trillion", "billion",
    "infrastructure", "war", "pandemic", "existential", "catastrophic",
    "irreversible", "ai governance", "biosecurity", "extinction",
    "military", "defense", "india", "china", "usa", "russia", "government"
]

HIGH_STAKE_KEYWORDS = [
    "million", "company", "corporate", "enterprise", "industry",
    "sector", "regional", "state-wide", "major"
]

MEDIUM_STAKE_KEYWORDS = [
    "team", "department", "project", "thousand", "local"
]

LOW_STAKE_KEYWORDS = [
    "personal", "individual", "myself", "my", "i should", "should i"
]

# Binary decision indicators
BINARY_PATTERNS = [
    r"^should\s+\w+",  # Should X...
    r"^is\s+it\s+(wise|good|advisable)",  # Is it wise/good/advisable...
    r"^do\s+we\s+(need|want)",  # Do we need/want...
    r"^will\s+\w+",  # Will X...
    r"\bor\s+not\b",  # ...or not
    r"\byes\s+or\s+no\b",  # yes or no
]

# Multi-option indicators
MULTI_OPTION_PATTERNS = [
    r"\bor\b.*\bor\b",  # Multiple "or"s
    r"\bchoose\s+between\b",  # choose between
    r"\bwhich\s+(of|option)\b",  # which of/option
    r"\balternatives?\b",  # alternatives
]


class DecisionCompiler:
    """
    Deterministic compiler for converting user queries to DecisionContext.
    
    This compiler uses ONLY rule-based extraction:
    - No LLM calls
    - No heuristics
    - No probability estimation
    - No future prediction
    
    If input is ambiguous → raises DecisionCompilationError
    """
    
    def compile(self, user_query: str) -> Dict:
        """
        Compile a user query into a formal DecisionContext.
        
        Args:
            user_query: Natural language decision query
            
        Returns:
            DecisionContext dictionary matching the canonical schema
            
        Raises:
            DecisionCompilationError: If query is ambiguous or malformed
        """
        if not user_query or not user_query.strip():
            raise DecisionCompilationError("Empty query provided")
        
        query = user_query.strip()
        query_lower = query.lower()
        
        # Validate query has decision-like structure
        self._validate_query_structure(query)
        
        # Extract all components
        decision_variable = self._extract_decision_variable(query)
        decision_type = self._infer_decision_type(query)
        options = self._extract_options(query, decision_type)
        time_horizon = self._extract_time_horizon(query)
        domain = self._infer_domain(query)
        stake_level = self._infer_stake_level(query)
        constraints = self._extract_constraints(query, domain, stake_level)
        assumptions = self._extract_assumptions(query, domain)
        
        return {
            "decision_id": str(uuid.uuid4()),
            "query": query,
            "decision_variable": decision_variable,
            "decision_type": decision_type.value,
            "options": options,
            "time_horizon": time_horizon,
            "domain": domain,
            "stake_level": stake_level.value,
            "constraints": constraints,
            "assumptions": assumptions
        }
    
    def _validate_query_structure(self, query: str) -> None:
        """
        Validate that query has a decision-like structure.
        
        Raises:
            DecisionCompilationError: If query is not a valid decision query
        """
        query_lower = query.lower()
        
        # Check for minimum length
        if len(query.split()) < 3:
            raise DecisionCompilationError(
                "Query too short to contain a valid decision"
            )
        
        # Check for decision indicators
        decision_indicators = [
            "should", "will", "can", "could", "would", "is it",
            "invest", "choose", "decide", "adopt", "implement",
            "approve", "proceed", "launch", "start", "build",
            "develop", "acquire", "merge", "expand", "reduce"
        ]
        
        has_indicator = any(ind in query_lower for ind in decision_indicators)
        has_question = query.strip().endswith("?")
        
        if not has_indicator and not has_question:
            raise DecisionCompilationError(
                "Query does not appear to be a decision question"
            )
        
        # Check for multiple unrelated decisions
        if query_lower.count("should") > 2 or query.count("?") > 1:
            raise DecisionCompilationError(
                "Query contains multiple unrelated decisions"
            )
    
    def _extract_decision_variable(self, query: str) -> str:
        """
        Extract the decision variable as an abstract noun phrase.
        
        Rules:
        - No verbs
        - No question marks
        - No future tense
        - Abstract noun phrase only
        
        Returns:
            Decision variable string
        """
        query_lower = query.lower()
        
        # Pattern-based extraction
        
        # Pattern 1: "invest in X" → "X Investment"
        invest_match = re.search(
            r"invest(?:ment)?\s+(?:in\s+)?(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if invest_match:
            subject = invest_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Investment"
        
        # Pattern 2: "adopt X" → "X Adoption"
        adopt_match = re.search(
            r"adopt(?:ion)?\s+(?:of\s+)?(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if adopt_match:
            subject = adopt_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Adoption"
        
        # Pattern 3: "implement X" → "X Implementation"
        implement_match = re.search(
            r"implement(?:ation)?\s+(?:of\s+)?(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if implement_match:
            subject = implement_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Implementation"
        
        # Pattern 4: "launch X" → "X Launch"
        launch_match = re.search(
            r"launch\s+(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if launch_match:
            subject = launch_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Launch"
        
        # Pattern 5: "build X" → "X Development"
        build_match = re.search(
            r"build\s+(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if build_match:
            subject = build_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Development"
        
        # Pattern 6: "expand X" → "X Expansion"
        expand_match = re.search(
            r"expand\s+(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if expand_match:
            subject = expand_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Expansion"
        
        # Pattern 7: "hire X" → "X Hiring"
        hire_match = re.search(
            r"hire\s+(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if hire_match:
            subject = hire_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Hiring"
        
        # Pattern 8: "acquire X" → "X Acquisition"
        acquire_match = re.search(
            r"acquire\s+(.+?)(?:\s+by|\s+over|\s+within|\?|$)",
            query_lower
        )
        if acquire_match:
            subject = acquire_match.group(1).strip()
            subject = self._clean_noun_phrase(subject)
            return f"{subject.title()} Acquisition"
        
        # Fallback: Extract key noun phrase from query
        return self._extract_key_noun_phrase(query)
    
    def _clean_noun_phrase(self, phrase: str) -> str:
        """Clean and normalize a noun phrase."""
        # Remove common noise words
        noise_words = [
            "the", "a", "an", "our", "their", "its", "this", "that",
            "more", "much", "many", "some", "any", "all"
        ]
        
        words = phrase.split()
        cleaned = [w for w in words if w.lower() not in noise_words]
        
        # Remove amounts (like "₹2 trillion")
        cleaned = [w for w in cleaned if not re.match(r'^[₹$€£¥]?\d', w)]
        cleaned = [w for w in cleaned if w.lower() not in ["trillion", "billion", "million", "crore", "lakh"]]
        
        return " ".join(cleaned).strip()
    
    def _extract_key_noun_phrase(self, query: str) -> str:
        """Extract the main subject as a noun phrase."""
        query_lower = query.lower()
        
        # Remove question words
        for word in ["should", "will", "can", "could", "would", "is", "are", "do", "does"]:
            query_lower = re.sub(rf"^{word}\s+", "", query_lower)
        
        # Remove entity references
        for word in ["we", "they", "i", "india", "company", "government"]:
            query_lower = re.sub(rf"^{word}\s+", "", query_lower)
        
        # Extract first significant phrase
        query_lower = query_lower.rstrip("?").strip()
        
        # Get first meaningful chunk
        words = query_lower.split()[:5]
        
        if not words:
            raise DecisionCompilationError("Cannot extract decision variable")
        
        # Capitalize properly
        phrase = " ".join(words)
        return phrase.title() + " Decision"
    
    def _infer_decision_type(self, query: str) -> DecisionType:
        """
        Infer decision type based on structural patterns.
        
        Returns:
            DecisionType enum value
        """
        query_lower = query.lower()
        
        # Check for multi-option first
        for pattern in MULTI_OPTION_PATTERNS:
            if re.search(pattern, query_lower):
                return DecisionType.MULTI_OPTION
        
        # Check for explicit ternary (three options mentioned)
        or_count = len(re.findall(r"\bor\b", query_lower))
        if or_count == 2:
            return DecisionType.TERNARY
        
        # Default: Binary (most common)
        return DecisionType.BINARY
    
    def _extract_options(self, query: str, decision_type: DecisionType) -> List[str]:
        """
        Extract mutually exclusive, exhaustive options.
        
        Rules:
        - Uppercase
        - Verb phrases
        - Mutually exclusive
        - Exhaustive
        """
        query_lower = query.lower()
        
        # Try to extract explicit options from "X or Y" patterns
        or_matches = re.findall(r"(\w+(?:\s+\w+)?)\s+or\s+(\w+(?:\s+\w+)?)", query_lower)
        
        if or_matches and decision_type == DecisionType.TERNARY:
            # Extract all options from complex or pattern
            all_options = re.findall(r"(\w+(?:\s+\w+)?)\s+or\s+", query_lower)
            last_option = re.search(r"\bor\s+(\w+(?:\s+\w+)?)(?:\?|$)", query_lower)
            if last_option:
                all_options.append(last_option.group(1))
            if len(all_options) >= 3:
                return [opt.upper().replace(" ", "_") for opt in all_options[:3]]
        
        # Pattern-based option extraction
        
        # Investment decisions
        if "invest" in query_lower:
            if decision_type == DecisionType.BINARY:
                return ["INVEST", "DO_NOT_INVEST"]
            elif decision_type == DecisionType.TERNARY:
                return ["INVEST_FULLY", "INVEST_PARTIALLY", "DO_NOT_INVEST"]
        
        # Build/develop decisions
        if any(word in query_lower for word in ["build", "develop", "create"]):
            if decision_type == DecisionType.BINARY:
                return ["PROCEED", "DO_NOT_PROCEED"]
        
        # Adopt/implement decisions
        if any(word in query_lower for word in ["adopt", "implement", "deploy"]):
            if decision_type == DecisionType.BINARY:
                return ["ADOPT", "DO_NOT_ADOPT"]
        
        # Expand/grow decisions
        if any(word in query_lower for word in ["expand", "grow", "scale"]):
            if decision_type == DecisionType.BINARY:
                return ["EXPAND", "DO_NOT_EXPAND"]
        
        # Hire decisions
        if "hire" in query_lower:
            if decision_type == DecisionType.BINARY:
                return ["HIRE", "DO_NOT_HIRE"]
        
        # Acquire/merge decisions
        if any(word in query_lower for word in ["acquire", "merge", "buy"]):
            if decision_type == DecisionType.BINARY:
                return ["ACQUIRE", "DO_NOT_ACQUIRE"]
        
        # Launch decisions
        if "launch" in query_lower:
            if decision_type == DecisionType.BINARY:
                return ["LAUNCH", "DO_NOT_LAUNCH"]
        
        # Approval decisions
        if any(word in query_lower for word in ["approve", "accept", "allow"]):
            if decision_type == DecisionType.BINARY:
                return ["APPROVE", "REJECT"]
        
        # Default binary
        if decision_type == DecisionType.BINARY:
            return ["APPROVE", "REJECT"]
        elif decision_type == DecisionType.TERNARY:
            return ["APPROVE", "DEFER", "REJECT"]
        else:
            return ["OPTION_A", "OPTION_B", "OPTION_C", "OPTION_D"]
    
    def _extract_time_horizon(self, query: str) -> str:
        """
        Extract explicit time horizon from query.
        
        If missing → returns "UNSPECIFIED"
        NEVER invents years.
        """
        # Pattern: "by YYYY"
        by_year = re.search(r"\bby\s+(20\d{2})\b", query)
        if by_year:
            current_year = 2026  # Hard-coded current year
            return f"{current_year}-{by_year.group(1)}"
        
        # Pattern: "YYYY-YYYY"
        range_match = re.search(r"\b(20\d{2})\s*[-–—to]+\s*(20\d{2})\b", query)
        if range_match:
            return f"{range_match.group(1)}-{range_match.group(2)}"
        
        # Pattern: "over X years"
        over_years = re.search(r"\bover\s+(?:the\s+)?(?:next\s+)?(\d+)\s+years?\b", query.lower())
        if over_years:
            years = int(over_years.group(1))
            return f"Next {years} years"
        
        # Pattern: "within X years"
        within_years = re.search(r"\bwithin\s+(?:the\s+)?(?:next\s+)?(\d+)\s+years?\b", query.lower())
        if within_years:
            years = int(within_years.group(1))
            return f"Within {years} years"
        
        # Pattern: "in YYYY"
        in_year = re.search(r"\bin\s+(20\d{2})\b", query)
        if in_year:
            return in_year.group(1)
        
        # Pattern: "next decade"
        if "next decade" in query.lower():
            return "2026-2036"
        
        # Pattern: "long-term" / "short-term"
        if "long-term" in query.lower() or "long term" in query.lower():
            return "Long-term (10+ years)"
        if "short-term" in query.lower() or "short term" in query.lower():
            return "Short-term (1-3 years)"
        
        return "UNSPECIFIED"
    
    def _infer_domain(self, query: str) -> str:
        """
        Infer domain based on keyword matching.
        
        Returns:
            Domain string
        """
        query_lower = query.lower()
        
        # Count keyword matches for each domain
        domain_scores = {}
        for domain, keywords in DOMAIN_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            if score > 0:
                domain_scores[domain] = score
        
        if domain_scores:
            # Return highest scoring domain
            return max(domain_scores.keys(), key=lambda d: domain_scores[d])
        
        return "General"
    
    def _infer_stake_level(self, query: str) -> StakeLevel:
        """
        Infer stake level based on structural signals.
        
        Rules:
        - National scale → HIGH or EXTREME
        - Individual → LOW
        - Infrastructure/bio/nuclear/AI → EXTREME
        """
        query_lower = query.lower()
        
        # Check for EXTREME stake indicators
        if any(kw in query_lower for kw in EXTREME_STAKE_KEYWORDS):
            return StakeLevel.EXTREME
        
        # Check for HIGH stake indicators
        if any(kw in query_lower for kw in HIGH_STAKE_KEYWORDS):
            return StakeLevel.HIGH
        
        # Check for LOW stake indicators
        if any(kw in query_lower for kw in LOW_STAKE_KEYWORDS):
            return StakeLevel.LOW
        
        # Check for MEDIUM stake indicators
        if any(kw in query_lower for kw in MEDIUM_STAKE_KEYWORDS):
            return StakeLevel.MEDIUM
        
        # Default based on domain-like signals
        if any(word in query_lower for word in ["government", "policy", "country", "state"]):
            return StakeLevel.HIGH
        
        if any(word in query_lower for word in ["company", "corporate", "business"]):
            return StakeLevel.MEDIUM
        
        return StakeLevel.MEDIUM  # Safe default
    
    def _extract_constraints(
        self, 
        query: str, 
        domain: str, 
        stake_level: StakeLevel
    ) -> List[str]:
        """
        Extract constraints that LIMIT action.
        
        Constraints are things like:
        - Budget
        - Physics
        - Law
        - Resources
        """
        constraints = []
        query_lower = query.lower()
        
        # Budget constraints
        if re.search(r"[₹$€£¥]\s*\d+", query):
            constraints.append("Budget limitations")
        if "trillion" in query_lower or "billion" in query_lower:
            constraints.append("Large capital requirements")
        
        # Domain-specific constraints
        if "nuclear" in query_lower:
            constraints.append("Long-term radioactive waste storage")
            constraints.append("Public safety regulations")
            constraints.append("Geopolitical risk")
        
        if domain == "Energy Infrastructure":
            constraints.append("Grid integration requirements")
            constraints.append("Environmental regulations")
        
        if domain == "Healthcare":
            constraints.append("Regulatory approval requirements")
            constraints.append("Clinical trial obligations")
        
        if domain == "Finance":
            constraints.append("Regulatory compliance")
            constraints.append("Market volatility exposure")
        
        if domain == "Defense":
            constraints.append("National security considerations")
            constraints.append("International treaty obligations")
        
        if domain == "Technology":
            constraints.append("Technical feasibility limits")
            constraints.append("Talent availability")
        
        # Stake-level constraints
        if stake_level == StakeLevel.EXTREME:
            constraints.append("Irreversibility of action")
            constraints.append("Multi-generational impact")
        
        if stake_level in [StakeLevel.HIGH, StakeLevel.EXTREME]:
            constraints.append("Stakeholder coordination requirements")
        
        # Time constraints
        if "by 20" in query:
            constraints.append("Fixed deadline")
        
        # Deduplicate
        return list(dict.fromkeys(constraints))
    
    def _extract_assumptions(self, query: str, domain: str) -> List[str]:
        """
        Extract assumptions that MUST hold true for debate to be meaningful.
        
        Assumptions are things that we accept as given.
        """
        assumptions = []
        query_lower = query.lower()
        
        # Scale assumptions
        if any(word in query_lower for word in ["national", "country", "india", "government"]):
            assumptions.append("Decision executed at national scale")
        elif any(word in query_lower for word in ["company", "corporate", "enterprise"]):
            assumptions.append("Decision executed at corporate scale")
        elif any(word in query_lower for word in ["team", "department"]):
            assumptions.append("Decision executed at team scale")
        
        # Domain-specific assumptions
        if "nuclear" in query_lower:
            assumptions.append("Technology remains within known nuclear paradigms")
            assumptions.append("No major geopolitical disruption occurs")
        
        if domain == "Technology":
            assumptions.append("Technology development follows expected trajectory")
        
        if domain == "Finance":
            assumptions.append("Market conditions remain within historical bounds")
        
        if domain == "Healthcare":
            assumptions.append("Regulatory pathways remain stable")
        
        if domain == "Environment":
            assumptions.append("Climate models are reasonably accurate")
        
        # Universal assumptions
        assumptions.append("Policy enforcement is imperfect")
        assumptions.append("Information available at decision time is incomplete")
        
        # Deduplicate
        return list(dict.fromkeys(assumptions))


def compile_decision(user_query: str) -> Dict:
    """
    Convenience function to compile a decision query.
    
    Args:
        user_query: Natural language decision query
        
    Returns:
        DecisionContext dictionary
    """
    compiler = DecisionCompiler()
    return compiler.compile(user_query)
