# File: agents/base_agent.py
class BaseAgent:
    """
    The base class for all agents.
    It provides a standardized way to initialize agents and log their actions.
    """
    def __init__(self, agent_id, name, agent_type, recorder):
        self.agent_id = agent_id     # e.g., "CA", "FA", "MA"
        self.name = name           # e.g., "CoordinatorAgent"
        self.agent_type = agent_type # e.g., "LLM-based", "Tool-based"
        self.recorder = recorder     # The shared DialogueRecorder instance

    def log(self, text, data=None):
        """
        A helper method for agents to log their actions or thoughts
        to the central dialogue recorder.
        """
        # The recorder's log method captures the agent's ID, name, role (type), and the message
        self.recorder.log(self.agent_id, self.name, self.agent_type, text, data)


