"""
PRDE World Model Generator
Phase 5 / Task 2

Converts a validated DecisionContext into N immutable World Models.
Each world represents a coherent but CONFLICTING future.

Core Principle: Worlds must disagree by construction.
- If all worlds agree, PRDE collapses into an ensemble
- If worlds can be merged, PRDE loses meaning

This generator maximizes EPISTEMIC TENSION, not realism.

NO randomness. NO sampling. NO shuffling.
Given the same DecisionContext, output is IDENTICAL.
"""

import hashlib
import uuid
from typing import Dict, List, Tuple
from enum import Enum


class WorldType(Enum):
    """Types of world scenarios."""
    OPTIMISTIC = "OPTIMISTIC"
    BASELINE = "BASELINE"
    PESSIMISTIC = "PESSIMISTIC"
    REGULATORY = "REGULATORY"  # Future use
    DISRUPTIVE = "DISRUPTIVE"  # Future use


class DecisionStance(Enum):
    """Structural bias of world toward decision."""
    FAVORS = "FAVORS"      # World structure naturally supports decision
    OPPOSES = "OPPOSES"    # World structure naturally punishes decision
    CONDITIONAL = "CONDITIONAL"  # Fragile balance


# Domain-specific STEEP templates for world generation
DOMAIN_STEEP_TEMPLATES = {
    "Energy Infrastructure": {
        "OPTIMISTIC": {
            "social": "Strong public support for energy transition; high trust in new technologies",
            "technological": "Rapid technological advancement; breakthroughs in efficiency and storage",
            "economic": "Favorable economics; declining costs; abundant capital availability",
            "environmental": "Climate urgency drives accelerated adoption; clear regulatory pathway",
            "political": "Stable governance; bipartisan support for energy investments"
        },
        "BASELINE": {
            "social": "Mixed public opinion; regional variations in acceptance",
            "technological": "Incremental improvements; no major breakthroughs expected",
            "economic": "Moderate growth; cost competitiveness remains challenging",
            "environmental": "Environmental regulations tighten gradually",
            "political": "Policy continuity with some uncertainty; moderate regulatory burden"
        },
        "PESSIMISTIC": {
            "social": "Public resistance to change; NIMBY movements gain strength",
            "technological": "Technical challenges persist; unforeseen obstacles emerge",
            "economic": "Economic headwinds; capital scarcity; cost overruns common",
            "environmental": "Environmental disasters increase pressure but also complexity",
            "political": "Political instability; frequent policy reversals; regulatory gridlock"
        }
    },
    "Technology": {
        "OPTIMISTIC": {
            "social": "High adoption rates; workforce adapts successfully to change",
            "technological": "Exponential capability growth; integration challenges solved",
            "economic": "Massive productivity gains; new market creation",
            "environmental": "Technology enables sustainability solutions",
            "political": "Supportive regulatory frameworks; international cooperation"
        },
        "BASELINE": {
            "social": "Gradual adoption; mixed workforce impacts",
            "technological": "Steady progress; some integration friction",
            "economic": "Moderate returns; competitive pressure",
            "environmental": "Neutral environmental impact",
            "political": "Emerging regulations; compliance burden increases"
        },
        "PESSIMISTIC": {
            "social": "Significant disruption; job displacement; social unrest",
            "technological": "Technical debt accumulates; security vulnerabilities emerge",
            "economic": "High costs; limited ROI; market saturation",
            "environmental": "Resource consumption concerns; e-waste issues",
            "political": "Restrictive regulations; antitrust actions; fragmented standards"
        }
    },
    "Finance": {
        "OPTIMISTIC": {
            "social": "Investor confidence high; risk appetite returns",
            "technological": "Fintech innovations reduce friction and costs",
            "economic": "Strong growth; low inflation; abundant liquidity",
            "environmental": "ESG momentum supports sustainable investments",
            "political": "Stable monetary policy; favorable tax environment"
        },
        "BASELINE": {
            "social": "Cautious sentiment; diversification preferred",
            "technological": "Steady digitization; legacy system challenges",
            "economic": "Moderate growth; inflation within target range",
            "environmental": "ESG compliance becomes standard requirement",
            "political": "Regulatory tightening; compliance costs rise"
        },
        "PESSIMISTIC": {
            "social": "Risk aversion dominates; flight to safety",
            "technological": "Cyber threats escalate; system failures possible",
            "economic": "Recession risk; credit contraction; defaults rise",
            "environmental": "Stranded asset risks materialize",
            "political": "Regulatory unpredictability; capital controls possible"
        }
    },
    "Healthcare": {
        "OPTIMISTIC": {
            "social": "Healthcare access improves; outcomes measurably better",
            "technological": "Breakthrough therapies; personalized medicine advances",
            "economic": "Cost efficiency gains; insurance coverage expands",
            "environmental": "Healthcare sustainability improves",
            "political": "Bipartisan healthcare reform; stable funding"
        },
        "BASELINE": {
            "social": "Incremental access improvements; disparities persist",
            "technological": "Steady innovation; long approval timelines",
            "economic": "Cost pressures continue; mixed reimbursement",
            "environmental": "Healthcare environmental footprint stable",
            "political": "Policy gridlock; funding uncertain"
        },
        "PESSIMISTIC": {
            "social": "Healthcare inequality worsens; trust in system declines",
            "technological": "Innovation stalls; safety concerns emerge",
            "economic": "Costs spiral; coverage gaps widen",
            "environmental": "Pandemic risk; environmental health threats",
            "political": "Healthcare becomes politically weaponized"
        }
    },
    "Infrastructure": {
        "OPTIMISTIC": {
            "social": "Strong public support for infrastructure investment",
            "technological": "Smart infrastructure technologies mature",
            "economic": "Infrastructure spending multiplier effects realized",
            "environmental": "Green infrastructure becomes cost-competitive",
            "political": "Infrastructure bill passes; sustained funding"
        },
        "BASELINE": {
            "social": "Mixed support; project-specific opposition",
            "technological": "Proven technologies preferred; innovation cautious",
            "economic": "Constrained budgets; cost-benefit scrutiny intense",
            "environmental": "Environmental review processes lengthen",
            "political": "Incremental funding; project delays common"
        },
        "PESSIMISTIC": {
            "social": "Infrastructure fatigue; public opposition grows",
            "technological": "Aging infrastructure; maintenance backlogs",
            "economic": "Funding crisis; cost overruns endemic",
            "environmental": "Climate impacts damage existing infrastructure",
            "political": "Political paralysis; infrastructure decay accelerates"
        }
    },
    "Defense": {
        "OPTIMISTIC": {
            "social": "National unity on defense priorities",
            "technological": "Defense technology leadership maintained",
            "economic": "Defense spending sustainable; industrial base strong",
            "environmental": "Defense sustainability initiatives succeed",
            "political": "Bipartisan defense consensus; allied cooperation"
        },
        "BASELINE": {
            "social": "Defense priorities debated; recruitment challenges",
            "technological": "Steady modernization; peer competition intense",
            "economic": "Budget pressures; prioritization required",
            "environmental": "Environmental compliance burden increases",
            "political": "Defense policy continuity with adjustments"
        },
        "PESSIMISTIC": {
            "social": "Defense recruitment crisis; morale issues",
            "technological": "Technology gaps emerge; adversary parity",
            "economic": "Defense industrial base deteriorates",
            "environmental": "Climate security threats multiply",
            "political": "Political dysfunction undermines readiness"
        }
    },
    "General": {
        "OPTIMISTIC": {
            "social": "Favorable social conditions; high public support",
            "technological": "Technology enables success",
            "economic": "Strong economic tailwinds; resources available",
            "environmental": "Environmental factors supportive",
            "political": "Political stability; regulatory clarity"
        },
        "BASELINE": {
            "social": "Mixed social dynamics; typical challenges",
            "technological": "Technology neutral; some friction",
            "economic": "Moderate conditions; resource constraints",
            "environmental": "Environmental factors manageable",
            "political": "Political uncertainty within normal range"
        },
        "PESSIMISTIC": {
            "social": "Social headwinds; opposition mounts",
            "technological": "Technology barriers emerge",
            "economic": "Economic challenges; resource scarcity",
            "environmental": "Environmental constraints tighten",
            "political": "Political instability; regulatory hostility"
        }
    }
}

# Domain-specific axiom templates
DOMAIN_AXIOM_TEMPLATES = {
    "Energy Infrastructure": {
        "OPTIMISTIC": [
            "Grid-scale energy storage costs decline 60% by mid-decade",
            "Public acceptance of new energy facilities exceeds 70%",
            "Capital markets provide abundant low-cost financing",
            "Regulatory approval processes complete within 18 months",
            "No major safety incidents occur during implementation",
            "Technology performance meets or exceeds specifications"
        ],
        "BASELINE": [
            "Energy technology costs follow historical learning curves",
            "Public acceptance varies significantly by region",
            "Capital availability constrained by competing priorities",
            "Regulatory approval timelines average 3-5 years",
            "Minor operational incidents occur but are managed",
            "Technology performance within expected variance"
        ],
        "PESSIMISTIC": [
            "Energy storage technology remains economically unviable",
            "Public opposition blocks multiple project sites",
            "Capital costs rise due to perceived risk premium",
            "Regulatory gridlock delays all major projects",
            "Safety incidents trigger public backlash",
            "Technology underperforms against specifications"
        ]
    },
    "Technology": {
        "OPTIMISTIC": [
            "AI capabilities advance faster than current projections",
            "Workforce successfully transitions to new roles",
            "Integration with existing systems proceeds smoothly",
            "Security vulnerabilities discovered early and patched",
            "Productivity gains exceed 30% within implementation period",
            "Regulatory frameworks enable rather than constrain innovation"
        ],
        "BASELINE": [
            "AI capabilities advance along current trajectory",
            "Workforce transition requires significant retraining",
            "Integration challenges cause moderate delays",
            "Security remains an ongoing operational concern",
            "Productivity gains of 10-20% achieved gradually",
            "Regulatory compliance burden manageable but growing"
        ],
        "PESSIMISTIC": [
            "AI capability improvements plateau unexpectedly",
            "Workforce displacement exceeds absorption capacity",
            "Integration failures require costly remediation",
            "Major security breach damages operations",
            "Productivity gains fail to offset implementation costs",
            "Regulatory actions restrict technology deployment"
        ]
    },
    "Finance": {
        "OPTIMISTIC": [
            "Market conditions remain favorable throughout period",
            "Credit spreads compress; financing costs decline",
            "Asset values appreciate above historical averages",
            "Regulatory environment supports financial innovation",
            "Economic growth exceeds baseline projections",
            "Currency stability maintained in key markets"
        ],
        "BASELINE": [
            "Market volatility within historical norms",
            "Credit conditions tighten gradually",
            "Asset values grow at historical average rates",
            "Regulatory compliance costs increase predictably",
            "Economic growth matches consensus forecasts",
            "Currency fluctuations manageable with hedging"
        ],
        "PESSIMISTIC": [
            "Market correction of 30%+ occurs within period",
            "Credit markets freeze; refinancing becomes difficult",
            "Asset values decline; write-downs required",
            "Regulatory changes strand existing investments",
            "Recession reduces demand and revenue",
            "Currency crisis impacts international operations"
        ]
    },
    "Healthcare": {
        "OPTIMISTIC": [
            "Clinical trials succeed and approval timelines shorten",
            "Reimbursement rates stabilize or improve",
            "Patient outcomes exceed clinical benchmarks",
            "Healthcare workforce capacity expands",
            "Technology integration proceeds without major issues",
            "Regulatory pathway clarifies and accelerates"
        ],
        "BASELINE": [
            "Clinical development follows historical timelines",
            "Reimbursement pressure intensifies but manageable",
            "Patient outcomes meet established benchmarks",
            "Healthcare workforce gaps persist regionally",
            "Technology integration requires ongoing investment",
            "Regulatory requirements increase steadily"
        ],
        "PESSIMISTIC": [
            "Clinical trials fail or face major setbacks",
            "Reimbursement cuts undermine economic viability",
            "Patient safety concerns emerge post-launch",
            "Healthcare workforce crisis impacts operations",
            "Technology systems experience critical failures",
            "Regulatory actions halt or reverse progress"
        ]
    },
    "General": {
        "OPTIMISTIC": [
            "Implementation proceeds ahead of schedule",
            "Stakeholder alignment achieved and maintained",
            "Resource availability exceeds requirements",
            "External conditions remain favorable throughout",
            "Leadership continuity ensures strategic coherence",
            "Early wins build momentum and credibility"
        ],
        "BASELINE": [
            "Implementation proceeds with typical challenges",
            "Stakeholder management requires ongoing effort",
            "Resources adequate but constrained",
            "External conditions present normal volatility",
            "Some leadership transitions occur",
            "Progress linear; no major surprises"
        ],
        "PESSIMISTIC": [
            "Implementation faces persistent delays",
            "Stakeholder conflicts escalate",
            "Resource shortfalls require difficult tradeoffs",
            "External shocks disrupt operations",
            "Leadership turnover undermines continuity",
            "Setbacks compound; recovery difficult"
        ]
    }
}


class WorldModelGenerator:
    """
    Generates immutable, internally consistent world models from DecisionContext.
    
    Core Principle: Worlds must DISAGREE by construction.
    - Maximizes epistemic tension, not realism
    - Each world is coherent internally but conflicts with others
    - Axioms are absolute and non-negotiable
    """
    
    def generate(self, decision_context: Dict) -> List[Dict]:
        """
        Generate exactly 3 world models from a DecisionContext.
        
        Args:
            decision_context: Validated DecisionContext from Decision Compiler
            
        Returns:
            List of 3 world models: [Optimistic, Baseline, Pessimistic]
            
        Output is DETERMINISTIC: same input = same output always.
        """
        worlds = [
            self._build_optimistic_world(decision_context),
            self._build_baseline_world(decision_context),
            self._build_pessimistic_world(decision_context)
        ]
        
        return worlds
    
    def _build_optimistic_world(self, decision_context: Dict) -> Dict:
        """Build the optimistic world model."""
        return self._build_world(
            decision_context,
            world_type=WorldType.OPTIMISTIC,
            decision_stance=DecisionStance.FAVORS
        )
    
    def _build_baseline_world(self, decision_context: Dict) -> Dict:
        """Build the baseline world model."""
        return self._build_world(
            decision_context,
            world_type=WorldType.BASELINE,
            decision_stance=DecisionStance.CONDITIONAL
        )
    
    def _build_pessimistic_world(self, decision_context: Dict) -> Dict:
        """Build the pessimistic world model."""
        return self._build_world(
            decision_context,
            world_type=WorldType.PESSIMISTIC,
            decision_stance=DecisionStance.OPPOSES
        )
    
    def _build_world(
        self,
        decision_context: Dict,
        world_type: WorldType,
        decision_stance: DecisionStance
    ) -> Dict:
        """
        Build a single world model.
        
        Args:
            decision_context: The decision context
            world_type: Type of world (OPTIMISTIC, BASELINE, PESSIMISTIC)
            decision_stance: Structural bias toward decision
            
        Returns:
            Complete world model dictionary
        """
        domain = decision_context.get("domain", "General")
        decision_variable = decision_context.get("decision_variable", "Unknown Decision")
        stake_level = decision_context.get("stake_level", "MEDIUM")
        time_horizon = decision_context.get("time_horizon", "UNSPECIFIED")
        
        # Generate deterministic UUID from context + world type
        world_id = self._generate_deterministic_uuid(decision_context, world_type)
        
        # Build scenario name
        scenario_name = self._build_scenario_name(
            decision_variable, world_type, domain
        )
        
        # Derive STEEP parameters
        steep = self._derive_steep(domain, world_type)
        
        # Derive axioms
        axioms = self._derive_axioms(
            domain, world_type, decision_variable, stake_level, time_horizon
        )
        
        # Derive forbidden assumptions
        forbidden = self._derive_forbidden_assumptions(
            domain, world_type, decision_variable
        )
        
        # Derive collapse conditions
        collapse = self._derive_collapse_conditions(
            domain, world_type, decision_variable, stake_level
        )
        
        return {
            "world_id": world_id,
            "scenario_name": scenario_name,
            "world_type": world_type.value,
            "steep": steep,
            "axioms": axioms,
            "forbidden_assumptions": forbidden,
            "decision_stance": decision_stance.value,
            "collapse_conditions": collapse
        }
    
    def _generate_deterministic_uuid(
        self, 
        decision_context: Dict, 
        world_type: WorldType
    ) -> str:
        """
        Generate a deterministic UUID based on context and world type.
        Same input always produces same UUID.
        """
        # Create stable string from key fields
        seed_parts = [
            decision_context.get("decision_id", ""),
            decision_context.get("query", ""),
            world_type.value
        ]
        seed_string = "|".join(seed_parts)
        
        # Hash to get deterministic bytes
        hash_bytes = hashlib.sha256(seed_string.encode()).digest()[:16]
        
        # Create UUID from bytes
        return str(uuid.UUID(bytes=hash_bytes))
    
    def _build_scenario_name(
        self,
        decision_variable: str,
        world_type: WorldType,
        domain: str
    ) -> str:
        """Build a descriptive scenario name."""
        prefixes = {
            WorldType.OPTIMISTIC: "Favorable",
            WorldType.BASELINE: "Expected",
            WorldType.PESSIMISTIC: "Adverse"
        }
        
        prefix = prefixes.get(world_type, "Unknown")
        
        # Clean decision variable for scenario name
        clean_variable = decision_variable.replace(" Decision", "").replace(" Investment", "")
        
        return f"{prefix} {clean_variable} Scenario"
    
    def _derive_steep(self, domain: str, world_type: WorldType) -> Dict:
        """
        Derive STEEP parameters based on domain and world type.
        
        Returns:
            Dictionary with social, technological, economic, environmental, political
        """
        # Get domain template, fallback to General
        domain_templates = DOMAIN_STEEP_TEMPLATES.get(
            domain, 
            DOMAIN_STEEP_TEMPLATES["General"]
        )
        
        # Get world type specific STEEP
        steep = domain_templates.get(
            world_type.value,
            domain_templates["BASELINE"]
        )
        
        return steep.copy()
    
    def _derive_axioms(
        self,
        domain: str,
        world_type: WorldType,
        decision_variable: str,
        stake_level: str,
        time_horizon: str
    ) -> List[str]:
        """
        Derive axioms for the world.
        
        Axioms are:
        - Absolute
        - Non-negotiable
        - Not up for debate
        - At least 4 per world
        """
        axioms = []
        
        # Get domain-specific axioms
        domain_axioms = DOMAIN_AXIOM_TEMPLATES.get(
            domain,
            DOMAIN_AXIOM_TEMPLATES["General"]
        )
        world_axioms = domain_axioms.get(
            world_type.value,
            domain_axioms["BASELINE"]
        )
        
        # Take first 4 axioms from template
        axioms.extend(world_axioms[:4])
        
        # Add stake-level specific axioms
        if stake_level == "EXTREME":
            stake_axioms = self._get_extreme_stake_axioms(world_type)
            axioms.append(stake_axioms)
        elif stake_level == "HIGH":
            stake_axioms = self._get_high_stake_axioms(world_type)
            axioms.append(stake_axioms)
        
        # Add time horizon axiom if specified
        if time_horizon and time_horizon != "UNSPECIFIED":
            time_axiom = self._get_time_horizon_axiom(world_type, time_horizon)
            if time_axiom:
                axioms.append(time_axiom)
        
        # Ensure at least 4 axioms
        while len(axioms) < 4:
            axioms.append(f"No fundamental change to {decision_variable} operating parameters")
        
        return axioms
    
    def _get_extreme_stake_axioms(self, world_type: WorldType) -> str:
        """Get axiom for EXTREME stake decisions."""
        if world_type == WorldType.OPTIMISTIC:
            return "Catastrophic risk scenarios do not materialize during period"
        elif world_type == WorldType.PESSIMISTIC:
            return "Multiple low-probability high-impact events occur simultaneously"
        else:
            return "Tail risks materialize at historical base rates"
    
    def _get_high_stake_axioms(self, world_type: WorldType) -> str:
        """Get axiom for HIGH stake decisions."""
        if world_type == WorldType.OPTIMISTIC:
            return "Key stakeholders maintain alignment throughout execution"
        elif world_type == WorldType.PESSIMISTIC:
            return "Critical stakeholder coalition fractures before completion"
        else:
            return "Stakeholder dynamics require active management"
    
    def _get_time_horizon_axiom(
        self, 
        world_type: WorldType, 
        time_horizon: str
    ) -> str:
        """Get axiom related to time horizon."""
        if world_type == WorldType.OPTIMISTIC:
            return f"Implementation completes ahead of {time_horizon} deadline"
        elif world_type == WorldType.PESSIMISTIC:
            return f"External factors extend timeline beyond {time_horizon}"
        else:
            return f"Timeline tracking to {time_horizon} with typical variance"
    
    def _derive_forbidden_assumptions(
        self,
        domain: str,
        world_type: WorldType,
        decision_variable: str
    ) -> List[str]:
        """
        Derive forbidden assumptions for the world.
        
        These are things that CANNOT be true in this world.
        Critical for agent isolation and preventing context bleed.
        """
        forbidden = []
        
        if world_type == WorldType.OPTIMISTIC:
            forbidden = [
                "Long-term regulatory paralysis",
                "Sustained economic recession during implementation",
                "Catastrophic technical failure",
                "Complete loss of stakeholder support",
                f"{decision_variable} faces fundamental disruption"
            ]
        elif world_type == WorldType.BASELINE:
            forbidden = [
                "Breakthrough technology emerges unexpectedly",
                "Complete systemic collapse",
                "Perfect execution with zero setbacks",
                "Total regulatory capture",
                f"{decision_variable} requirements change fundamentally"
            ]
        elif world_type == WorldType.PESSIMISTIC:
            forbidden = [
                "Unexpected technological breakthrough",
                "Spontaneous resolution of structural challenges",
                "Favorable regulatory reform",
                "Market conditions dramatically improve",
                f"{decision_variable} costs decline unexpectedly"
            ]
        
        return forbidden
    
    def _derive_collapse_conditions(
        self,
        domain: str,
        world_type: WorldType,
        decision_variable: str,
        stake_level: str
    ) -> List[str]:
        """
        Derive unique failure modes for this world.
        
        These are used later to test robustness.
        """
        collapse = []
        
        if world_type == WorldType.OPTIMISTIC:
            collapse = [
                "Public trust collapse after single high-profile failure",
                "Key champion departure destabilizes support",
                "Overcommitment leads to resource exhaustion",
                f"{decision_variable} success triggers unforeseen second-order effects"
            ]
        elif world_type == WorldType.BASELINE:
            collapse = [
                "Regulatory delay exceeds time horizon buffer",
                "Incremental cost overruns compound to critical threshold",
                "Leadership transition disrupts continuity",
                f"{decision_variable} falls below minimum viability"
            ]
        elif world_type == WorldType.PESSIMISTIC:
            collapse = [
                "Capital exhaustion before breakeven",
                "Cascade of failures overwhelms recovery capacity",
                "Stakeholder abandonment reaches critical mass",
                f"{decision_variable} becomes politically toxic"
            ]
        
        # Add stake-level specific collapse conditions
        if stake_level == "EXTREME":
            collapse.append("Irreversible damage occurs before detection")
        elif stake_level == "HIGH":
            collapse.append("Sunk costs trigger escalation of commitment")
        
        return collapse


def generate_worlds(decision_context: Dict) -> List[Dict]:
    """
    Convenience function to generate worlds from a decision context.
    
    Args:
        decision_context: Validated DecisionContext
        
    Returns:
        List of 3 world models
    """
    generator = WorldModelGenerator()
    return generator.generate(decision_context)
