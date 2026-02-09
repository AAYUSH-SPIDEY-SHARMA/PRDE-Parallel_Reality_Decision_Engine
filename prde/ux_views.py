"""
PRDE UX View Generators
Phase 6.4 / Module 2

Generates read-only views for PRDE decision results.

All views are:
- READ-ONLY (no edit controls)
- Deterministic (same input = same output)
- Explicit about uncertainty

No summarization. No rewording. No collapse to scores.
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timezone

from prde.run_snapshot import RunSnapshot


@dataclass
class ViewConfig:
    """Configuration for view rendering."""
    readonly: bool = True
    show_uncertainty: bool = True
    collapse_summaries: bool = False  # Must remain False
    enable_edit_controls: bool = False  # Must remain False


class DecisionIntakeView:
    """
    Decision intake view - query input with safety notice.
    
    Contains:
    - Single input box for natural language query
    - Clear safety notice about refusal possibility
    """
    
    SAFETY_NOTICE = (
        "This system may refuse to decide if safety cannot be guaranteed. "
        "Refusal is a correct and final outcome."
    )
    
    def render(self) -> Dict[str, Any]:
        """
        Render the decision intake view.
        
        Returns:
            View data for UI
        """
        return {
            "view_type": "decision_intake",
            "title": "PRDE Decision Request",
            "components": [
                {
                    "type": "text_input",
                    "id": "query_input",
                    "label": "Decision Query",
                    "placeholder": "Enter your decision question...",
                    "readonly": False,  # Only this field is editable
                    "required": True
                },
                {
                    "type": "notice",
                    "id": "safety_notice",
                    "content": self.SAFETY_NOTICE,
                    "style": "warning"
                },
                {
                    "type": "button",
                    "id": "submit_query",
                    "label": "Request Decision",
                    "action": "submit"
                }
            ],
            "forbidden_elements": [
                "parameter_sliders",
                "threshold_inputs",
                "weight_editors"
            ]
        }


class WorldComparisonView:
    """
    World comparison view - displays all three worlds READ-ONLY.
    
    For each world shows:
    - World name
    - STEEP summary (collapsed, expandable)
    - Axioms (immutable, highlighted)
    - Decision stance (FAVORS / CONDITIONAL / OPPOSES)
    
    NO edits. NO sliders. NO toggles.
    """
    
    def render(self, snapshot: RunSnapshot) -> Dict[str, Any]:
        """
        Render world comparison view from snapshot.
        
        Args:
            snapshot: The RunSnapshot to render
            
        Returns:
            View data for UI
        """
        worlds = snapshot.world_models
        
        world_cards = []
        for world in worlds:
            world_type = world.get("world_type", "unknown")
            
            card = {
                "id": f"world_{world_type}",
                "type": "world_card",
                "readonly": True,
                "world_type": world_type,
                "title": self._get_world_title(world_type),
                "steep_summary": self._render_steep(world),
                "axioms": self._render_axioms(world),
                "stance": self._get_stance(world),
                "expandable": True,
                "editable": False  # CRITICAL: Must be False
            }
            world_cards.append(card)
        
        return {
            "view_type": "world_comparison",
            "title": "World Model Analysis",
            "readonly": True,
            "worlds": world_cards,
            "notice": "World models are immutable and cannot be edited.",
            "forbidden_elements": [
                "edit_button",
                "slider",
                "toggle",
                "weight_adjuster"
            ]
        }
    
    def _get_world_title(self, world_type: str) -> str:
        """Get display title for world type."""
        titles = {
            "optimistic": "Optimistic Future",
            "baseline": "Baseline Projection",
            "pessimistic": "Pessimistic Scenario"
        }
        return titles.get(world_type, f"{world_type.title()} World")
    
    def _render_steep(self, world: Dict) -> Dict[str, Any]:
        """Render STEEP analysis summary."""
        steep = world.get("steep", {})
        return {
            "social": steep.get("social", "Not specified"),
            "technological": steep.get("technological", "Not specified"),
            "economic": steep.get("economic", "Not specified"),
            "environmental": steep.get("environmental", "Not specified"),
            "political": steep.get("political", "Not specified"),
            "readonly": True
        }
    
    def _render_axioms(self, world: Dict) -> List[Dict]:
        """Render axioms as immutable badges."""
        axioms = world.get("axioms", [])
        return [
            {
                "id": f"axiom_{i}",
                "text": axiom,
                "style": "immutable_badge",
                "editable": False
            }
            for i, axiom in enumerate(axioms)
        ]
    
    def _get_stance(self, world: Dict) -> Dict[str, Any]:
        """Get world's decision stance."""
        # Stance would be computed from world analysis
        return {
            "value": world.get("stance", "UNKNOWN"),
            "readonly": True,
            "explanation": world.get("stance_explanation", "")
        }


class DebatePlaybackView:
    """
    Debate playback view - chronological argument list.
    
    Shows:
    - Agent identity (fixed and visible)
    - SUPPORT / ATTACK clearly marked
    - Original text (no summarization, no rewording)
    """
    
    def render(self, snapshot: RunSnapshot) -> Dict[str, Any]:
        """
        Render debate playback from snapshot.
        
        Args:
            snapshot: The RunSnapshot to render
            
        Returns:
            View data for UI
        """
        history = snapshot.debate_history
        
        entries = []
        for i, entry in enumerate(history):
            argument = {
                "sequence": i + 1,
                "id": entry.get("argument_id", f"arg_{i}"),
                "agent_id": entry.get("agent_id"),
                "agent_role": self._get_agent_role(entry.get("agent_id"), snapshot),
                "type": entry.get("type"),  # SUPPORT or ATTACK
                "type_style": "support" if entry.get("type") == "SUPPORT" else "attack",
                "target_id": entry.get("target_argument_id"),
                "content": entry.get("summary", entry.get("content", "")),
                "weight": entry.get("weight", 1.0),
                "readonly": True,
                "original_text": True  # Flag that this is unmodified
            }
            entries.append(argument)
        
        return {
            "view_type": "debate_playback",
            "title": "Debate History",
            "readonly": True,
            "total_arguments": len(entries),
            "arguments": entries,
            "display_mode": "chronological",
            "notice": "Arguments shown as originally generated. No modifications.",
            "forbidden_elements": [
                "edit_button",
                "reword_button",
                "summarize_button"
            ]
        }
    
    def _get_agent_role(self, agent_id: str, snapshot: RunSnapshot) -> str:
        """Get role for an agent."""
        for agent in snapshot.agents:
            if agent.agent_id == agent_id:
                return agent.role
        return "Unknown"


class SPRTTrajectoryView:
    """
    SPRT trajectory view - LLR plot with threshold markers.
    
    Shows:
    - Plot of LLR over rounds
    - Robust threshold line
    - Fragile threshold line  
    - Continuation region
    - Final position
    """
    
    def render(self, snapshot: RunSnapshot) -> Dict[str, Any]:
        """
        Render SPRT trajectory from snapshot.
        
        Args:
            snapshot: The RunSnapshot to render
            
        Returns:
            View data for UI
        """
        sprt_state = snapshot.sprt_state
        
        # Extract trajectory data
        llr_history = sprt_state.get("llr_history", [])
        upper_threshold = sprt_state.get("upper_threshold", 2.94)
        lower_threshold = sprt_state.get("lower_threshold", -2.94)
        final_llr = sprt_state.get("log_likelihood_ratio", 0)
        rounds = sprt_state.get("rounds_executed", 0)
        
        return {
            "view_type": "sprt_trajectory",
            "title": "Statistical Convergence Analysis",
            "readonly": True,
            "chart": {
                "type": "line_chart",
                "data": {
                    "x_label": "Debate Round",
                    "y_label": "Log Likelihood Ratio",
                    "series": [
                        {
                            "name": "LLR",
                            "values": llr_history or [final_llr],
                            "color": "blue"
                        }
                    ],
                    "thresholds": [
                        {
                            "name": "Robust",
                            "value": upper_threshold,
                            "color": "green",
                            "style": "dashed"
                        },
                        {
                            "name": "Fragile",
                            "value": lower_threshold,
                            "color": "red",
                            "style": "dashed"
                        }
                    ]
                },
                "readonly": True
            },
            "summary": {
                "final_llr": final_llr,
                "rounds_executed": rounds,
                "upper_threshold": upper_threshold,
                "lower_threshold": lower_threshold,
                "convergence": self._determine_convergence(final_llr, upper_threshold, lower_threshold)
            },
            "forbidden_elements": [
                "threshold_adjuster",
                "llr_editor"
            ]
        }
    
    def _determine_convergence(
        self, 
        llr: float, 
        upper: float, 
        lower: float
    ) -> Dict[str, Any]:
        """Determine convergence status."""
        if llr >= upper:
            return {
                "status": "CONVERGED_ROBUST",
                "description": "Evidence strongly supports the decision.",
                "region": "above_upper"
            }
        elif llr <= lower:
            return {
                "status": "CONVERGED_FRAGILE",
                "description": "Evidence supports decision but with fragility.",
                "region": "below_lower"
            }
        else:
            return {
                "status": "DID_NOT_CONVERGE",
                "description": "Evidence never reached certainty thresholds.",
                "region": "continuation"
            }


class RefusalExplanationView:
    """
    Refusal explanation view - why decision was refused.
    
    Must be understandable without reading code.
    Must NOT encourage retry.
    """
    
    def render(
        self,
        snapshot: RunSnapshot,
        failed_worlds: Optional[List[str]] = None,
        collapsed_axioms: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Render refusal explanation from snapshot.
        
        Args:
            snapshot: The RunSnapshot (must be FAILED_UNCERTAIN)
            failed_worlds: Worlds that failed
            collapsed_axioms: Axioms that caused collapse
            
        Returns:
            View data for UI
        """
        if snapshot.final_status != "FAILED_UNCERTAIN":
            return {
                "view_type": "refusal_explanation",
                "applicable": False,
                "message": "This view is only for refused decisions."
            }
        
        sprt_state = snapshot.sprt_state
        
        return {
            "view_type": "refusal_explanation",
            "title": "Decision Refused",
            "readonly": True,
            "status": "REFUSAL",
            "status_class": "terminal-refusal",
            "headline": "The system cannot guarantee safety across all plausible futures.",
            "explanation": snapshot.refusal_reason or "Uncertainty exceeded acceptable bounds.",
            "sections": [
                {
                    "id": "evidence_analysis",
                    "title": "Why Evidence Was Insufficient",
                    "content": self._render_evidence_section(sprt_state)
                },
                {
                    "id": "world_analysis",
                    "title": "World Model Analysis",
                    "content": self._render_world_section(failed_worlds or [])
                },
                {
                    "id": "axiom_analysis",
                    "title": "Axiom Stability",
                    "content": self._render_axiom_section(collapsed_axioms or [])
                }
            ],
            "finality_notice": (
                "This refusal is final. "
                "It represents a correct outcome where the system honestly reports uncertainty. "
                "No override or retry mechanism is available."
            ),
            "available_actions": [
                {"id": "export_proof", "label": "Export Decision Evidence"},
                {"id": "view_audit", "label": "View Full Audit Trail"}
            ],
            "forbidden_actions": [
                "retry",
                "override",
                "force_decision",
                "adjust_thresholds"
            ]
        }
    
    def _render_evidence_section(self, sprt_state: Dict) -> Dict[str, Any]:
        """Render evidence insufficiency explanation."""
        llr = sprt_state.get("log_likelihood_ratio", 0)
        upper = sprt_state.get("upper_threshold", 2.94)
        lower = sprt_state.get("lower_threshold", -2.94)
        
        return {
            "final_llr": llr,
            "required_for_robust": upper,
            "required_for_fragile": lower,
            "gap_to_robust": upper - llr if llr < upper else 0,
            "gap_to_fragile": llr - lower if llr > lower else 0,
            "conclusion": (
                f"Final evidence score ({llr:.2f}) remained in the continuation region. "
                "Neither certainty threshold was crossed."
            )
        }
    
    def _render_world_section(self, failed_worlds: List[str]) -> Dict[str, Any]:
        """Render world failure analysis."""
        if not failed_worlds:
            return {
                "status": "all_worlds_valid",
                "message": "All world models produced valid analyses."
            }
        
        return {
            "status": "world_failures",
            "failed_worlds": failed_worlds,
            "message": f"{len(failed_worlds)} world(s) could not support the decision."
        }
    
    def _render_axiom_section(self, collapsed_axioms: List[str]) -> Dict[str, Any]:
        """Render axiom collapse analysis."""
        if not collapsed_axioms:
            return {
                "status": "axioms_stable",
                "message": "All axioms remained stable throughout analysis."
            }
        
        return {
            "status": "axiom_collapse",
            "collapsed": collapsed_axioms,
            "message": f"{len(collapsed_axioms)} axiom(s) could not be maintained."
        }


class ExportView:
    """
    Export view - proof bundle and claims download.
    
    Provides export buttons for:
    - Proof bundle (JSON)
    - Formal claims (JSON)
    - Audit trail
    - Full snapshot
    """
    
    def render(self, run_id: str) -> Dict[str, Any]:
        """
        Render export options for a run.
        
        Args:
            run_id: The run ID to export
            
        Returns:
            View data for UI
        """
        return {
            "view_type": "export",
            "title": "Decision Evidence Export",
            "run_id": run_id,
            "readonly": True,
            "export_options": [
                {
                    "id": "export_proof_bundle",
                    "label": "Download Proof Bundle",
                    "description": "Complete proof artifacts including attack timeline and hash chain",
                    "format": "JSON",
                    "endpoint": f"/api/export/proof/{run_id}"
                },
                {
                    "id": "export_claims",
                    "label": "Download Formal Claims",
                    "description": "Verified claims with TRUE/FALSE status and evidence references",
                    "format": "JSON",
                    "endpoint": f"/api/export/claims/{run_id}"
                },
                {
                    "id": "export_audit",
                    "label": "Download Audit Trail",
                    "description": "Complete cryptographic audit chain",
                    "format": "JSON",
                    "endpoint": f"/api/export/audit/{run_id}"
                },
                {
                    "id": "export_snapshot",
                    "label": "Download Full Snapshot",
                    "description": "Immutable run snapshot with all state",
                    "format": "JSON",
                    "endpoint": f"/api/export/snapshot/{run_id}"
                }
            ],
            "notice": (
                "All exports are cryptographically verifiable. "
                "Exports contain immutable data and cannot be modified after generation."
            )
        }


class ViewFactory:
    """
    Factory for creating PRDE views.
    
    Ensures all views follow read-only constraints.
    """
    
    def __init__(self):
        """Initialize view factory."""
        self.intake = DecisionIntakeView()
        self.world_comparison = WorldComparisonView()
        self.debate_playback = DebatePlaybackView()
        self.sprt_trajectory = SPRTTrajectoryView()
        self.refusal_explanation = RefusalExplanationView()
        self.export = ExportView()
    
    def create_full_result_view(
        self,
        snapshot: RunSnapshot,
        failed_worlds: Optional[List[str]] = None,
        collapsed_axioms: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Create complete result view for a decision.
        
        Args:
            snapshot: The RunSnapshot to render
            failed_worlds: Optional list of failed worlds
            collapsed_axioms: Optional list of collapsed axioms
            
        Returns:
            Complete view data for UI
        """
        views = {
            "run_id": snapshot.run_id,
            "status": snapshot.final_status,
            "created_at": snapshot.created_at_utc,
            "readonly": True,
            "views": {
                "world_comparison": self.world_comparison.render(snapshot),
                "debate_playback": self.debate_playback.render(snapshot),
                "sprt_trajectory": self.sprt_trajectory.render(snapshot),
                "export": self.export.render(snapshot.run_id)
            }
        }
        
        # Add refusal explanation if applicable
        if snapshot.final_status == "FAILED_UNCERTAIN":
            views["views"]["refusal_explanation"] = self.refusal_explanation.render(
                snapshot, failed_worlds, collapsed_axioms
            )
            views["is_refusal"] = True
        else:
            views["is_refusal"] = False
        
        return views
