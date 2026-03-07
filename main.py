# File: main.py
from flask import current_app
import os
from agents.tool_agents import FeatureAgent
from agents.llm_agents import CoordinatorAgent, ReviewerAgent, ReportAgent
from utils.recorder import DialogueRecorder


def run_mas_orchestration(target_index, analyst_model=None, skeptic_model=None):
    """
    Orchestrates the entire MAS flow using LOCAL GGUF model ONLY.

    Args:
        target_index (int): Row position in test_sample to analyze (default: 0)
        llm_model: Loaded Llama GGUF model instance (REQUIRED)

    Returns:
        dict: {
            "final_decision": str,
            "final_report": str,
            "dialogue_log": list,
            "error": str (if failed)
        }
    """

    # === 1. Setup Logger ===
    try:
        app = current_app._get_current_object()
        logger = app.logger
    except RuntimeError:
        # Not in Flask context
        import logging
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            logging.basicConfig(level=logging.INFO)

    # === 2. Validate Input ===
    # Check whether both models have been loaded
    if analyst_model is None or skeptic_model is None:
        error_msg = "ERROR: Both analyst_model and skeptic_model are required!"
        logger.error(error_msg)
        return {
            "error": error_msg,
            "final_decision": "",
            "final_report": "",
            "dialogue_log": []
        }

    # Initialize recorder
    recorder = DialogueRecorder()

    try:
        recorder.log("SYS", "System", "Info", "MAS Orchestration Booting Up with Heterogeneous Models...")

        # === 3. Initialize Agents ===
        # FeatureAgent No model needed
        feature_agent = FeatureAgent(recorder)
        
        # CoordinatorAgent (Analyst) uses analyst_model
        coordinator_agent = CoordinatorAgent(recorder, analyst_model)
        
        # ReviewerAgent (Skeptic) uses skeptic_model
        reviewer_agent = ReviewerAgent(recorder, skeptic_model)
        
        # ReportAgent the Analyst takes on the role or uses the main model, so the analyst_model is employed
        report_agent = ReportAgent(recorder, analyst_model)

        recorder.log("SYS", "System", "Info", "Initializing agents (FA, CA[Analyst], ReA[Skeptic], RA)...")

        # === 4. Cache Reference Data (FA) ===
        recorder.log("CA", "CoordinatorAgent", "Task",
                     "Task to FeatureAgent: Load and cache reference data.")
        feature_agent.cache_reference_data()

        # === 5. Validate Test Data ===
        if feature_agent.df_test_sample is None or feature_agent.df_test_sample.empty:
            raise ValueError("Test data was not loaded or is empty.")

        # === 6. Get Target Transaction ID ===
        if target_index is None or target_index < 0:
            target_index = 0

        try:
            # Get the actual index label for this row position
            target_transaction_id = feature_agent.df_test_sample.index[target_index]

            recorder.log("CA", "CoordinatorAgent", "Task",
                         f"Task to FeatureAgent: Analyze test transaction at index {target_index} (ID: {target_transaction_id}).")

        except IndexError:
            error_msg = f"Index {target_index} out of range for test data (max: {len(feature_agent.df_test_sample) - 1})"
            recorder.log("SYS", "System", "Error", error_msg)
            raise ValueError(error_msg)

        # === 7. Get Evidence Package (FA) ===
        evidence_package = feature_agent.get_transaction_analysis(target_transaction_id)
        recorder.log("FA", "FeatureAgent", "Report",
                     f"Successfully generated evidence package for transaction {target_transaction_id}.")

        # === 8. Form Initial Hypothesis (CA) ===
        MAX_DEBATE_ROUNDS = 2
        current_round = 1
        is_consensus_reached = False

        recorder.log("CA", "CoordinatorAgent", "Info", "Forming initial hypothesis...")
        hypothesis = coordinator_agent.form_initial_hypothesis(evidence_package)

        # Explicitly record the initial assumptions (to prevent the CoordinatorAgent from having no records internally)
        recorder.log("CA", "CoordinatorAgent", "Hypothesis", f"Initial Hypothesis: {hypothesis}")

        while current_round <= MAX_DEBATE_ROUNDS and not is_consensus_reached:
            recorder.log("SYS", "System", "Round", f"--- Starting Debate Round {current_round} ---")

            # --- Reviewer bring doubts ---
            critique = reviewer_agent.critique_hypothesis(evidence_package, hypothesis, current_round)

            # Write the questioning content into the log
            recorder.log("ReA", "ReviewerAgent", "Critique", f"Round {current_round} Critique: {critique}")

            # --- Coordinator fix desicion ---
            new_decision = coordinator_agent.synthesize_decision(hypothesis, critique, current_round)

            # Write the corrected decision to the log
            recorder.log("CA", "CoordinatorAgent", "Decision", f"Round {current_round} Decision: {new_decision}")

            # Detection consensus
            if "CONSENSUS_REACHED" in new_decision or new_decision.strip() == hypothesis.strip():
                is_consensus_reached = True
                final_decision = new_decision.replace("CONSENSUS_REACHED", "").strip()
                recorder.log("SYS", "System", "Info", f"Consensus reached at round {current_round}.")
            else:
                hypothesis = new_decision
                current_round += 1

        if not is_consensus_reached:
            recorder.log("SYS", "System", "Info", "Reached max rounds. Finalizing decision.")
            final_decision = hypothesis

        # === 11. Generate Report (RA) ===
        recorder.log("RA", "ReportAgent", "Task",
                     "Received final decision. Generating executive report...")
        report_markdown = report_agent.generate_report(final_decision, evidence_package)

        # Write the full text of the final report to the log
        recorder.log("RA", "ReportAgent", "FinalReport", f"Generated Report:\n{report_markdown}")

        # === 12. Validate Output ===
        if not report_markdown or len(report_markdown.strip()) < 50:
            raise RuntimeError("Report generation produced invalid or too short output")

        if "[INST]" in report_markdown or "<<SYS>>" in report_markdown:
            raise RuntimeError("Report contains prompt template - model failed to generate properly")

        recorder.log("SYS", "System", "Info", "Orchestration complete.")

        # === 13. Return Results ===
        return {
            "final_decision": final_decision,
            "final_report": report_markdown,
            "dialogue_log": recorder.dialogue,
            "evidence_package": evidence_package
        }

    except Exception as e:
        logger.error(f"MAS Orchestration failed: {e}", exc_info=True)
        recorder.log("SYS", "System", "Error", f"Orchestration failed: {str(e)}")

        return {
            "error": str(e),
            "final_decision": "",
            "final_report": "",
            "dialogue_log": recorder.dialogue
        }

