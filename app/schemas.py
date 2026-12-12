from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TopKProb(BaseModel):
    variety: str
    prob: float


class VarietyBreakdown(BaseModel):
    variety: str
    count: int
    percentage: float


class GrainPrediction(BaseModel):
    grain_id: int
    crop_url: Optional[str] = None
    predicted_class: str
    confidence: float
    low_confidence: bool
    top3: List[TopKProb] = Field(default_factory=list)
    bbox_norm: List[float] = Field(default_factory=list)
    length_px: float = 0.0
    width_px: float = 0.0
    lw_ratio: float = 0.0
    chalkiness_pct: float = 0.0
    discolored: bool = False
    size_class: str = "HEAD"
    is_broken: bool = False
    audited_class: Optional[str] = None
    excluded: bool = False
    changed: bool = False


class ClassificationResponse(BaseModel):
    run_id: str
    filename: str
    image_url: str
    mode: str
    status: str
    total_grains: int
    dominant_variety: str
    dominant_percentage: float
    inference_time_sec: float
    breakdown: List[VarietyBreakdown]
    metrics: Dict[str, Any] = Field(default_factory=dict)
    grains: List[GrainPrediction]


class SaveScanRequest(BaseModel):
    run_id: str
    filename: str
    image_url: str
    inspector: str = "admin"
    product_name: str = ""
    variety_name: str = ""
    batch_no: str = ""
    order_no: str = ""
    status: str
    total_grains: int
    dominant_variety: str
    dominant_percentage: float
    breakdown: List[VarietyBreakdown]
    metrics: Dict[str, Any] = Field(default_factory=dict)
    grains: List[GrainPrediction]


class GrainAuditPatch(BaseModel):
    grain_id: int
    audited_class: Optional[str] = None
    excluded: bool = False
    changed: bool = False


class AuditActionRequest(BaseModel):
    action: str  # "approve" | "reject" | "save"
    actor: str = "supervisor"
    note: str = ""
    grains: Optional[List[GrainAuditPatch]] = None


class NewClassRequest(BaseModel):
    name: str


class UserCreateRequest(BaseModel):
    username: str
    full_name: str
    role: str = "Inspector"  # Admin | Supervisor | Inspector
    department: str = "VCA Quality Lab"


class SpecProfileRequest(BaseModel):
    name: str
    min_purity: float = 95.0
    max_broken: float = 2.0
    min_lw_ratio: float = 3.5
    max_chalky: float = 10.0


class TrainingRunRequest(BaseModel):
    run_name: str
    base_model: str = "best_convnext_oriented.pth"
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    epochs: int = 5
    learning_rate: float = 0.0001
    actor: str = "admin"