# File: agents/llm_agents.py
import json
import pandas as pd
import os
import numpy as np
from agents.base_agent import BaseAgent


# 1. --- Base LLM Agent Class ---
class LLMAgent(BaseAgent):
    """
    Base class for all LLM-powered agents.
    Uses local GGUF model via llama-cpp-python's Chat Completion API.
    """

    def __init__(self, agent_id, name, role, recorder, llm_model):
        super().__init__(agent_id, name, role, recorder)
        self.llm_model = llm_model

        if self.llm_model:
            self.log(f"LLM Agent initialized. (Model: Instruct/Chat Mode)")
        else:
            self.log("ERROR: No LLM model provided! Agent will fail.")
            raise ValueError("LLM model is required for agent initialization.")

    def query_llm(self, system_prompt, user_prompt, temperature=0.1):
        """
        Sends a chat query to the local GGUF model using create_chat_completion.
        This automatically handles prompt templates (Llama-3, Mistral, etc.).
        """
        if not self.llm_model:
            raise RuntimeError("ERROR: No LLM model available!")

        try:
            self.log("Querying LOCAL GGUF model (Chat Mode)...")

            # Construct messages list for Chat API
            messages = [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": user_prompt}
            ]

            # Call the model
            # temperature=0.1 is better for logic/reasoning tasks
            response = self.llm_model.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                repeat_penalty=1.1,  # Prevent repetition
                top_p=0.95,
            )

            # Extract content
            content = response['choices'][0]['message']['content'].strip()

            if not content:
                raise RuntimeError("ERROR: Empty response from model!")

            return content

        except Exception as e:
            self.log(f"CRITICAL ERROR querying LOCAL GGUF model: {e}")
            raise


# 2. --- Coordinator Agent ---
class CoordinatorAgent(LLMAgent):
    """
    The 'Project Manager' agent. Forms initial hypothesis
    and synthesizes final decision after debate.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("CA", "CoordinatorAgent", "LLM-based", recorder, llm_model)

    def _prepare_evidence(self, evidence_package):
        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})

        # Serialize simply
        def safe_serialize(d):
            return json.dumps({k: v for k, v in d.items() if pd.notna(v)}, indent=2, default=str)

        return safe_serialize(raw_data), safe_serialize(context)

    def form_initial_hypothesis(self, evidence_package):
        """
        Creates a risk hypothesis based on evidence with PRE-CALCULATED features
        to guide the LLM's reasoning.
        """
        self.log("Forming initial hypothesis...")
        
        # Retain the original data preparation for presenting complete evidence at the bottom of the Prompt
        raw_str, context_str = self._prepare_evidence(evidence_package)

        # 2. === Mathematical calculation and logical judgment ===
        # Try to extract the values directly from evidence_package
        tx_data = evidence_package.get('target_transaction', {}) 
        history = evidence_package.get('contextual_evidence', {})   
        
        # Safely obtain the value, with the default being 0 or 1 to prevent errors
        try:
            amount = float(tx_data.get('amount', 0))
            user_avg = float(history.get('avg_transaction_amt_for_customer', 1))
            if user_avg <= 0: user_avg = 1.0
            
            past_fraud = int(history.get('past_fraud_count_for_customer', 0))
            fraud_rate = float(history.get('fraud_rate_at_merchant', 0))
        except (ValueError, TypeError):
            # If the conversion fails, use the default value
            amount, user_avg, past_fraud, fraud_rate = 0, 1, 0, 0

        # --- A.History Analysis ---
        history_flags = []
        risk_score_boost = 0 # Used to finally prompt the model's confidence
        
        if past_fraud > 0:
            history_flags.append(f"CRITICAL RED FLAG: User has {past_fraud} CONFIRMED past fraud incidents!")
            history_flags.append("-> Implication: This user is a known fraudster. Risk is inherently HIGH.")
            risk_score_boost += 5
        elif fraud_rate > 0.5:
             history_flags.append(f"WARING: Customer fraud rate is high ({fraud_rate:.2%}).")
             risk_score_boost += 3
        else:
            history_flags.append("History Clean: No past fraud found.")

        # --- B. Amount Analysis ---
        amount_flags = []
        ratio = amount / user_avg
        
        if ratio > 3.0:
            amount_flags.append(f"AMOUNT SPIKE: Transaction is {ratio:.1f}x larger than user average ({amount} vs {user_avg}).")
            amount_flags.append("-> Implication: Possible Stolen Card (cashing out).")
            risk_score_boost += 2
        elif ratio < 0.1:
            amount_flags.append(f"ABNORMALLY SMALL: Transaction is only {ratio:.2f}x of average.")
            amount_flags.append("-> Implication: Possible Card Testing (checking if card works).")
            # A small amount does not guarantee safety. If the offender is a repeat offender, it still poses a high risk
            if past_fraud > 0:
                amount_flags.append("-> CONTEXT: Since user has past fraud, this small amount is highly suspicious (Testing).")
        else:
            amount_flags.append(f"Amount Normal: Consistent with user history ({ratio:.1f}x).")

        # Concatenate the analysis results into strings
        pre_calc_section = "\n".join(history_flags + [""] + amount_flags)

        # 3. === Prompt ===
        
        # System Prompt: Grant expert status and mandate compliance with the logic of pre-computation
        # enforce XML output
        system_prompt = (
            "You are a Senior Fraud Analyst. \n"
            "CRITICAL RULES:\n"
            "1. **TRUST THE PRE-CALCULATED FLAGS**: The system has already done the math for you below.\n"
            "2. **HISTORY IS KING**: If `past_fraud_count` > 0, the transaction is HIGH RISK, regardless of the amount.\n"
            "3. **BE DECISIVE**: Do not be ambiguous. If red flags exist, label it Fraud.\n\n"
            "=== CRITICAL OUTPUT RULES ===\n"
            "1. NO FENCE-SITTING: You MUST make a binary choice. You are NOT allowed to output 'Medium Risk', 'Unsure', or ask for 'Human Review'.\n"
            "2. You MUST conclude the transaction as either purely HIGH RISK (Fraud) or LOW RISK (Legitimate).\n"
            "3. AT THE VERY END of your response, you MUST include your final decision in exactly this XML tag format:\n"
            "   If Fraud: <DECISION>FRAUD</DECISION>\n"
            "   If Legitimate: <DECISION>LEGITIMATE</DECISION>"
        )

        # User Prompt: display the pre-calculated results versus the original data
        user_prompt = (
            f"Please analyze this transaction.\n\n"
            
            f"=== SYSTEM PRE-CALCULATED ANALYSIS (READ THIS FIRST) ===\n"
            f"{pre_calc_section}\n"
            f"===========================================================\n\n"
            
            f"### Raw Transaction Data:\n{raw_str}\n\n"
            f"### Raw Context:\n{context_str}\n\n"
            
            "Task: Analyze the risk based on the System Analysis above.\n"
            "1. Is this behavior normal? (Refer to the System Analysis flags)\n"
            "2. Are there any red flags? (List the flags from the analysis)\n"
            "3. Conclusion: Likely Fraud or Legitimate? (If past fraud > 0, say Likely Fraud)\n\n"
            "Response:"
        )

        # 4. call LLM
        summary = self.query_llm(system_prompt, user_prompt)
        
        self.log(f"Generated Hypothesis: {summary[:100]}...")
        return summary

    def synthesize_decision(self, hypothesis, critique, round_num=1):
        """
        Synthesizes the final decision.
        """
        self.log(f"Synthesizing decision for Round {round_num}...")

        system_prompt = (
            "You are a Senior Fraud Analyst making a FINAL decision after a debate with a Skeptic.\n"
            "Review your initial hypothesis and the skeptic's critique. Update your decision if the critique is valid.\n\n"
            "=== CRITICAL OUTPUT RULES ===\n"
            "1. NO FENCE-SITTING: You MUST make a binary choice. You are NOT allowed to output 'Medium Risk', 'Unsure', or ask for 'Human Review'.\n"
            "2. You MUST conclude the transaction as either purely HIGH RISK (Fraud) or LOW RISK (Legitimate).\n"
            "3. AT THE VERY END of your response, you MUST include your final decision in exactly this XML tag format:\n"
            "   If Fraud: <DECISION>FRAUD</DECISION>\n"
            "   If Legitimate: <DECISION>LEGITIMATE</DECISION>\n"
            "   If you agree with the Skeptic and reach a final conclusion, you can also output 'STATUS: CONSENSUS_REACHED'."
        )

        user_prompt = (
            f"--- DEBATE ROUND {round_num} ---\n\n"
            f"[Current Hypothesis]: {hypothesis}\n\n"
            f"[Skeptic's Critique]: {critique}\n\n"
            "Task: Update the fraud risk assessment.\n"
            "Format:\n"
            "THOUGHTS: (Brief reasoning)\n"
            "DECISION: (Updated Hypothesis)\n"
            "STATUS: (Type 'CONSENSUS_REACHED' if finished)"
        )

        raw_content = self.query_llm(system_prompt, user_prompt, temperature=0.1)

        # Robust cleaning: remove Markdown formatting if model adds it
        clean_content = raw_content.replace("```", "").strip()

        self.log(f"Synthesized Decision (Round {round_num}) complete.")
        return clean_content


# 3. --- Reviewer Agent ---
class ReviewerAgent(LLMAgent):
    """
    The 'Debater' agent. Challenges the Coordinator's hypothesis.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("ReA", "ReviewerAgent", "LLM-based (Debater)", recorder, llm_model)

    def critique_hypothesis(self, evidence_package, hypothesis_text, round_num=1):
        self.log("Analyzing hypothesis for logical flaws...")

        # Prepare data (reuse helper logic if possible, or duplicate for safety)
        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})
        raw_str = json.dumps({k: v for k, v in raw_data.items() if pd.notna(v)}, indent=2, default=str)
        ctx_str = json.dumps({k: v for k, v in context.items() if pd.notna(v)}, indent=2, default=str)

        system_prompt = (
            "Your role is a Skeptic Reviewer.\n"
            "1. Challenge the Coordinator if they missed a Critical Red Flag (e.g., high past fraud count).\n"
            "2. Challenge the Coordinator if they are hallucinating (e.g., getting numbers wrong).\n"
            "3. BUT, do not dismiss 'High Risk' just because the amount is small. Fraudsters often test cards with small amounts."
            "If the user has a bad history, you MUST support the High Risk assessment."
            "Do not just argue for the sake of arguing. Look at the facts. If the Coordinator missed the 'past_fraud_count', point it out immediately."
        )

        user_prompt = (
            f"Transaction: {raw_str}\n"
            f"History: {ctx_str}\n\n"
            f"Coordinator says: '{hypothesis_text}'\n\n"
            "Task: Provide ONE strong reason why the Coordinator might be wrong and this is actually a VALID transaction.\n"
            "Critique:"
        )

        critique = self.query_llm(system_prompt, user_prompt, temperature=0.2)
        return critique


# 4. --- Report Agent ---
class ReportAgent(LLMAgent):
    """
    The 'Scribe' agent. Formats final decision into a report.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("RA", "ReportAgent", "LLM-based", recorder, llm_model)

    def generate_report(self, final_decision, evidence_package):
        self.log("Generating final report...")

        target_tx = evidence_package.get('target_transaction', {})
        context_ev = evidence_package.get('contextual_evidence', {})

        # Simplify evidence for the report
        key_evidence = {
            "amount": target_tx.get('amount'),
            "category": target_tx.get('category'),
            "user_avg_amount": context_ev.get('avg_transaction_amt_for_customer'),
            "past_fraud_count": context_ev.get('past_fraud_count_for_customer')
        }
        evidence_str = json.dumps(key_evidence, indent=2, default=str)

        system_prompt = (
            "You are a professional reporter. Summarize the investigation into a clean Markdown format."
        )

        user_prompt = (
            f"Final Decision: {final_decision}\n"
            f"Key Evidence: {evidence_str}\n\n"
            "Generate a Markdown report with:\n"
            "# Final Fraud Assessment\n"
            "## Executive Summary\n"
            "## Key Evidence\n"
            "## Conclusion"
        )

        report_text = self.query_llm(system_prompt, user_prompt, temperature=0.1)
        return report_text
