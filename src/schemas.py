from pydantic import BaseModel
from typing import List


class RawLogicAudit(BaseModel):
    """
    Schema that matches EXACTLY what Claude outputs.
    This should only change if you change the prompt format.
    """
    original_statement: str
    logical_fallacy_detected: bool
    fallacy_type: str
    explanation: str


class LogicAudit(BaseModel):
    """
    Final, canonical schema used for training and storage.
    This is your student-ready dataset format.
    """
    original_statement: str
    logical_fallacy_detected: bool
    primary_fallacy: str
    secondary_fallacies: List[str] = []
    teacher_label_raw: str
    explanation: str
