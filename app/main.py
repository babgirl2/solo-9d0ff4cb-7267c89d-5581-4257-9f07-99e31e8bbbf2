"""FastAPI 入口：提交生成请求、查询结果、取消，并查看近期轮次。"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engine import CANCELLED, BatchEngine, Request, RequestSnapshot
from .model import TinyRNN, tokenize_text


class CreateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="提示词文本")
    seed: int = Field(..., description="随机种子，决定抽样序列")
    max_tokens: int = Field(..., gt=0, le=512, description="最多生成词元数")


class RequestSummary(BaseModel):
    id: str
    prompt: str
    seed: int
    max_tokens: int
    status: str
    stop_reason: str | None
    n_generated: int


class RequestDetail(RequestSummary):
    generated_token_ids: list[int]
    generated_tokens: list[str]
    started_round: int | None
    last_round: int | None = Field(
        None, description="最近一次生效的轮次；状态/停止原因/词元数均出自这一轮发布"
    )
    error: str | None


class CancelResponse(BaseModel):
    id: str
    cancelled: bool
    status: str
    stop_reason: str | None = Field(None, description="取消生效后的停止原因，正常为 cancelled")
    applied: bool = Field(..., description="取消是否已在本响应中生效")


class RoundView(BaseModel):
    round: int
    batch_size: int
    request_ids: list[str]
    sampled: dict[str, int]
    adopted: dict[str, bool] = Field(
        ..., description="本轮抽样的词元是否已采纳进结果；false 表示该请求的取消已在本轮生效"
    )
    finished: dict[str, str]
    admitted: list[str] = Field(..., description="本轮收尾时准入、下一轮开始运行的请求 id")


def _detail(snap: RequestSnapshot) -> RequestDetail:
    """把引擎快照转成响应模型；所有字段同源，不做二次读取。"""
    return RequestDetail(
        id=snap.id,
        prompt=snap.prompt,
        seed=snap.seed,
        max_tokens=snap.max_tokens,
        status=snap.status,
        stop_reason=snap.stop_reason,
        n_generated=snap.n_generated,
        generated_token_ids=list(snap.generated),
        generated_tokens=list(snap.generated_tokens),
        started_round=snap.started_round,
        last_round=snap.last_round,
        error=snap.error,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    capacity = int(os.environ.get("BATCH_CAPACITY", "4"))
    round_interval = float(os.environ.get("ROUND_INTERVAL", "0"))
    app.state.model = TinyRNN()
    app.state.engine = BatchEngine(
        app.state.model,
        capacity=capacity,
        round_interval=round_interval,
    )
    app.state.engine.start()
    try:
        yield
    finally:
        app.state.engine.stop()


app = FastAPI(
    title="连续组批 NumPy 小模型服务",
    version="1.0.0",
    description=(
        "固定批容量的连续组批推理服务。提交 (prompt, seed, max_tokens) 后，"
        "相同输入在独跑与混合组批下产生完全相同的词元序列；"
        "支持查询结果、取消请求与查看每轮组批情况。"
    ),
    lifespan=lifespan,
)


@app.post("/requests", response_model=RequestDetail, status_code=202, tags=["requests"])
def create_request(body: CreateRequest) -> RequestDetail:
    if not tokenize_text(body.prompt):
        raise HTTPException(
            status_code=422,
            detail="prompt must contain at least one alphanumeric word",
        )
    engine: BatchEngine = app.state.engine
    req = Request(
        id=uuid.uuid4().hex,
        prompt=body.prompt,
        seed=int(body.seed),
        max_tokens=body.max_tokens,
    )
    engine.submit(req)
    snap = engine.get(req.id)
    if snap is None:  # pragma: no cover - 刚提交的请求必然存在
        raise HTTPException(status_code=500, detail="request vanished after submit")
    return _detail(snap)


@app.get("/requests", response_model=list[RequestSummary], tags=["requests"])
def list_requests() -> list[RequestSummary]:
    engine: BatchEngine = app.state.engine
    return [
        RequestSummary(
            id=snap.id,
            prompt=snap.prompt,
            seed=snap.seed,
            max_tokens=snap.max_tokens,
            status=snap.status,
            stop_reason=snap.stop_reason,
            n_generated=snap.n_generated,
        )
        for snap in engine.list_snapshots()
    ]


@app.get("/requests/{request_id}", response_model=RequestDetail, tags=["requests"])
def get_request(request_id: str) -> RequestDetail:
    engine: BatchEngine = app.state.engine
    snap = engine.get(request_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="request not found")
    return _detail(snap)


@app.post("/requests/{request_id}/cancel", response_model=CancelResponse, tags=["requests"])
def cancel_request(request_id: str) -> CancelResponse:
    engine: BatchEngine = app.state.engine
    snap = engine.get(request_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="request not found")
    accepted = engine.request_cancel(request_id)
    if not accepted:
        # 重新读取终态快照，避免报出受理前的旧状态
        snap = engine.get(request_id)
        detail = (
            f"request already in terminal state: {snap.status}/{snap.stop_reason}"
            if snap is not None
            else "request not found"
        )
        raise HTTPException(status_code=409, detail=detail)
    final = engine.wait_cancel_applied(request_id, timeout=5.0)
    if final is None:  # pragma: no cover - 已受理的取消必然在有限轮内生效
        raise HTTPException(status_code=500, detail="cancel accepted but request vanished")
    return CancelResponse(
        id=request_id,
        cancelled=True,
        status=final.status,
        stop_reason=final.stop_reason,
        applied=final.status == CANCELLED,
    )


@app.get("/rounds", response_model=list[RoundView], tags=["rounds"])
def recent_rounds(limit: int = 20) -> list[RoundView]:
    engine: BatchEngine = app.state.engine
    return [
        RoundView(
            round=rec.round,
            batch_size=rec.batch_size,
            request_ids=rec.request_ids,
            sampled=rec.sampled,
            adopted=rec.adopted,
            finished=rec.finished,
            admitted=rec.admitted,
        )
        for rec in engine.recent_rounds(limit=limit)
    ]


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    return {"status": "ok"}
