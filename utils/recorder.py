# File: utils/recorder.py
import time
import json


class DialogueRecorder:
    """
    Handles logging all agent messages and formatting the
    final JSON output.
    """

    def __init__(self):
        self.dialogue = []
        self.start_time = time.time()

    # --- FIX (TypeError): Modified to accept extra arguments without crashing ---
    def log(self, agent_id, agent_name, role, text, *args, **kwargs):
        """Logs a single message to the dialogue history."""
        entry = {
            "timestamp": f"{time.time() - self.start_time:.2f}s",
            "agent_id": agent_id,
            "agent_name": agent_name,
            "role": role,
            "text": text,
        }
        self.dialogue.append(entry)
        # Also print to console for debugging
        print(f"[{entry['timestamp']}][{agent_id}] {text}")

    # --- FIX 1 (TypeError): This function now correctly accepts both arguments ---
    def get_final_results(self, final_decision, report_markdown):
        """Formats the successful result package for the frontend."""
        return {
            "dialogue": self.dialogue,
            "final_decision": final_decision,
            "report_markdown": report_markdown,
            "error": None
        }

    # --- FIX 2 (AttributeError): Added the missing error handler ---
    def get_error_results(self, error_message):
        """
        Logs the fatal error and returns a structured error response
        for the frontend.
        """
        self.log("SYS", "SystemBoot", "System", f"FATAL ERROR: {error_message}")
        return {
            "dialogue": self.dialogue,
            "final_decision": {
                "decision_text": "Analysis failed.",
                "final_assessment_from_llm": "Error"
            },
            "report_markdown": f"## System Error\n\nA fatal error occurred during analysis:\n\n```\n{error_message}\n```",
            "error": str(error_message)
        }

